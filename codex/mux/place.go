package mux

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// Needs is what a service takes while it runs, in the words of the daemon that gives it a place (dsh). It counts with
// this until it uses it, so a number that is too large keeps others out and one that is too small lets too many in.
type Needs struct {
	MemoryMiB int       `yaml:"memory_mib" json:"memory_mib,omitempty"` // main memory of its own; dsh takes 1024 when it is left out
	Cores     float64   `yaml:"cores" json:"cores,omitempty"`           // dsh takes 1
	Files     []string  `yaml:"files" json:"files,omitempty"`           // must be there, besides gguf, cwd and the program
	Programs  []string  `yaml:"programs" json:"programs,omitempty"`
	GPU       *GPUNeeds `yaml:"gpu" json:"gpu,omitempty"`
	Service   string    `yaml:"-" json:"service,omitempty"` // a service that has to be offered there
}

// GPUNeeds are the graphics dies a service takes. A card with two of them counts twice.
type GPUNeeds struct {
	Kind      string   `yaml:"kind" json:"kind,omitempty"` // as dsh names it, gfx900 for example
	Dies      int      `yaml:"dies" json:"dies"`           // 1 when it is left out
	MemoryMiB int      `yaml:"memory_mib" json:"memory_mib,omitempty"`
	Alone     bool     `yaml:"alone" json:"alone,omitempty"`  // nobody else may use these dies
	FreeShare *float64 `yaml:"-" json:"free_share,omitempty"` // how much of a die has to be free, 0 to 1; dsh asks nine tenths for alone
}

// UnmarshalYAML refuses a word it does not know: a misspelled need would be a promise that nobody checks.
func (n *Needs) UnmarshalYAML(node *yaml.Node) error {
	type plain Needs
	b, err := yaml.Marshal(node)
	if err != nil {
		return err
	}
	dec := yaml.NewDecoder(bytes.NewReader(b))
	dec.KnownFields(true)
	if err := dec.Decode((*plain)(n)); err != nil {
		return fmt.Errorf("needs: %w", err)
	}
	if n.MemoryMiB < 0 || n.Cores < 0 {
		return fmt.Errorf("needs: memory_mib and cores cannot be negative")
	}
	if g := n.GPU; g != nil {
		if g.Dies == 0 {
			g.Dies = 1
		}
		if g.Dies < 0 || g.MemoryMiB < 0 {
			return fmt.Errorf("needs.gpu: dies and memory_mib cannot be negative")
		}
	}
	return nil
}

// asks is what the service needs with what its other lines say must be there: its tokenizer, its folder and its
// program. Nil when service.yaml does not say what it needs.
func (c *ServiceConfig) asks() *Needs {
	if c.Needs == nil {
		return nil
	}
	n := *c.Needs
	n.Files = append([]string(nil), n.Files...)
	n.Programs = append([]string(nil), n.Programs...)
	for _, path := range []string{c.GGUF, c.Cwd} {
		// what is in the service's own folder is there wherever the service is
		if filepath.IsAbs(path) && !within(path, c.Dir) {
			n.Files = append(n.Files, path)
		}
	}
	if filepath.IsAbs(c.Command[0]) && !within(c.Command[0], c.Dir) {
		n.Programs = append(n.Programs, c.Command[0])
	}
	return &n
}

func within(path, dir string) bool {
	return dir != "" && strings.HasPrefix(filepath.Clean(path)+"/", filepath.Clean(dir)+"/")
}

// grant says that a service may start, and on which machine.
type grant struct {
	lease   string   // "" when there is none
	none    string   // why there is none, for a service that needs one
	dies    []string // the dies the lease holds, by their address on the bus
	machine string   // "" for this one
	socket  string   // leads to the daemon of that machine
}

// notStarted is why `up` started nothing.
type notStarted struct{ code, why string }

func (e notStarted) Error() string { return e.why }

// thisMachine is what a request names when it means the machine that is asked.
const thisMachine = "local"

func isThisMachine(name string) bool {
	host, _ := os.Hostname()
	host, _, _ = strings.Cut(host, ".")
	return name == thisMachine || strings.EqualFold(name, host)
}

// findPlace asks dsh for a lease. on is a machine, thisMachine, or "" for any whose mux has the service: dsh picks.
func (s *Server) findPlace(name string, needs Needs, on string) (*grant, error) {
	message := map[string]any{"op": "place", "for": "mux " + name}
	if on != "" {
		message["target"] = on
	}
	if on != thisMachine {
		needs.Service = offerName(name)
	}
	message["needs"] = needs
	answer, err := s.dsh.ask(message, s.dsh.within)
	if err != nil {
		return nil, err
	}
	g := &grant{lease: answer.Lease, dies: answer.GPUs}
	if !answer.Here {
		g.machine, g.socket = answer.Target, answer.Socket
	}
	return g, nil
}

// place finds where the service may start. On this machine the weights that mux keeps for it count as its own. They
// are given up when it cannot have the dies they lie on, so they delay a start and never prevent it.
func (e *Service) place(on string) (*grant, error) {
	kept := e.weightsOn()
	if len(kept) == 0 || (on != "" && on != thisMachine) {
		return e.placeWith(on, e.cfg.asks())
	}
	g, err := e.placeWith(thisMachine, e.cfg.asks().less(kept))
	why := ""
	switch {
	case err != nil && e.refusedAgain():
		why = err.Error()
	case err != nil:
		return nil, err // the room can be there at the next try, and loading again takes minutes
	case !holds(g.dies, kept):
		e.s.giveBack(g.lease)
		why = fmt.Sprintf("its place is on %s", strings.Join(g.dies, ", "))
	default:
		e.mu.Lock()
		e.refusals = 0
		e.mu.Unlock()
		return g, nil
	}
	e.s.logf("service %s: starts without the weights kept for it: %s", e.name, why)
	e.dropWeights()
	return e.placeWith(on, e.cfg.asks())
}

// refusedAgain reports whether the service was refused a place before this time as well.
func (e *Service) refusedAgain() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.refusals++
	if e.refusals < 2 {
		return false
	}
	e.refusals = 0
	return true
}

// weightsOn is how many bytes of weights mux keeps for the service on each die.
func (e *Service) weightsOn() map[string]int64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	on := map[string]int64{}
	for _, g := range e.weights {
		on[g.on] += g.bytes
	}
	return on
}

// holds reports whether a lease has every die that the weights lie on. Without a lease nobody has moved the service.
func holds(dies []string, kept map[string]int64) bool {
	if len(dies) == 0 {
		return true
	}
	for die := range kept {
		if !slices.Contains(dies, die) {
			return false
		}
	}
	return true
}

// less is what is needed besides the weights that are kept. A die with kept weights is not empty, so `alone` goes by
// the leases on it and no longer by its free memory.
func (n *Needs) less(kept map[string]int64) *Needs {
	if n == nil || n.GPU == nil {
		return n
	}
	out, gpu := *n, *n.GPU
	none := 0.0
	gpu.FreeShare = &none
	if len(kept) >= gpu.Dies {
		least := int64(math.MaxInt64)
		for _, bytes := range kept {
			least = min(least, bytes)
		}
		gpu.MemoryMiB = max(0, gpu.MemoryMiB-int(least>>20))
	}
	out.GPU = &gpu
	return &out
}

// placeWith finds where the service may start with these needs. When nobody gives places, that is here, unless this
// machine lacks what it needs. The error says why it may not start, with the numbers.
func (e *Service) placeWith(on string, needs *Needs) (*grant, error) {
	here := on == "" || on == thisMachine
	if needs == nil {
		if !here {
			return nil, notStarted{"no_needs", fmt.Sprintf("the service.yaml of %s does not say what it needs, so it starts only where it is asked for", e.name)}
		}
		return &grant{}, e.lacking(nil)
	}
	if on == "" && !e.isOffered() {
		on = thisMachine // the daemon does not know yet that this machine has the service
	}
	g, err := e.s.findPlace(e.name, *needs, on)
	var silent noAnswer
	var no refusal
	switch {
	case errors.As(err, &silent) && here:
		return &grant{none: err.Error()}, e.lacking(needs)
	case errors.As(err, &no):
		return nil, notStarted{no.code, no.text}
	case err != nil:
		return nil, notStarted{"no_answer", err.Error()}
	}
	return g, nil
}

// lacking looks at this machine for a service that nobody gave a place: whether its cards are in it, its files are
// there, and the memory it asks for is free. What others were promised only dsh knows.
func (e *Service) lacking(needs *Needs) error {
	why := []string(nil)
	if needs == nil {
		needs = &Needs{}
	}
	if lack := e.s.cards.lacks(e.cfg.Device, needs.GPU); lack != "" {
		why = append(why, lack)
	}
	for _, path := range needs.Files {
		if _, err := os.Stat(path); err != nil {
			why = append(why, err.Error())
		}
	}
	for _, path := range needs.Programs {
		if _, err := os.Stat(path); err != nil && filepath.IsAbs(path) {
			why = append(why, err.Error())
		}
	}
	if free, err := availableMiB(e.s.meminfo); err == nil && free < needs.MemoryMiB {
		why = append(why, fmt.Sprintf("%d MiB of memory are available, and %d are asked for", free, needs.MemoryMiB))
	}
	if len(why) == 0 {
		return nil
	}
	return notStarted{"no_room", strings.Join(why, "; ")}
}

var memAvailable = regexp.MustCompile(`(?m)^MemAvailable:\s+(\d+) kB`)

func availableMiB(path string) (int, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	m := memAvailable.FindSubmatch(b)
	if m == nil {
		return 0, fmt.Errorf("%s has no MemAvailable", path)
	}
	kib, err := strconv.Atoi(string(m[1]))
	return kib / 1024, err
}

// ---- up ----------------------------------------------------------------------------------------

// UpAnswer is a service that `up` was said to, as its machine shows it.
type UpAnswer struct {
	ServiceInfo
	Host string `json:"host,omitempty"` // the machine it is on, when that is another one
}

// Up starts a service on the machine that dsh picks, or on the one that is named, and says so in that machine's host
// file. When no machine has room it starts nothing and says why.
func (s *Server) Up(name, on string) (*UpAnswer, error) {
	if on != "" && isThisMachine(on) {
		on = thisMachine
	}
	e := s.svcs[name]
	if e == nil {
		return s.upForAnother(name, on)
	}
	e.upMu.Lock()
	defer e.upMu.Unlock()
	if (on == "" || on == thisMachine) && e.hasProcess() { // it runs, or starts again as soon as it has stopped
		return e.upHere(nil)
	}
	g, err := e.place(on)
	if err != nil {
		e.refused(err.Error())
		return nil, err
	}
	if g.machine == "" {
		return e.upHere(g)
	}
	answer, err := s.handOver(g, name)
	if err == nil && e.wantUp() && !e.hasProcess() { // it could not start here, and it has its place now
		err = s.SetServiceUp(name, false)
	}
	return answer, err
}

// upHere wants the service up on this machine, with the place it was given.
func (e *Service) upHere(g *grant) (*UpAnswer, error) {
	if path := e.s.cfg.Path; path != "" {
		if err := SetUpInFile(path, e.name, true); err != nil {
			if g != nil {
				e.s.giveBack(g.lease)
			}
			return nil, err
		}
	}
	if g != nil {
		e.mu.Lock()
		spare := e.next
		e.next = g
		e.mu.Unlock()
		if spare != nil {
			e.s.giveBack(spare.lease)
		}
	}
	e.SetDesired(true)
	return &UpAnswer{ServiceInfo: e.Info()}, nil
}

// upForAnother starts a service that only the mux of another machine has. That one says what it needs.
func (s *Server) upForAnother(name, on string) (*UpAnswer, error) {
	if on == thisMachine {
		return nil, notStarted{"service_not_found", fmt.Sprintf("no service %q here", name)}
	}
	message := map[string]any{"op": "connect", "service": offerName(name)}
	if on != "" {
		message["target"] = on
	}
	said, err := askMux(s.dsh.socket, message, muxLine{Op: "needs", Service: name})
	if err != nil {
		return nil, notStarted{"service_not_found", fmt.Sprintf("no service %q here, and none on another machine: %v", name, err)}
	}
	g, err := s.findPlace(name, *said.Needs, on)
	var no refusal
	switch {
	case errors.As(err, &no):
		return nil, notStarted{no.code, no.text}
	case err != nil:
		return nil, notStarted{"no_answer", err.Error()}
	}
	return s.handOver(g, name)
}

// ---- from mux to mux ---------------------------------------------------------------------------

// muxLine is what the mux of one machine says to that of another, over the connection that their daemons lead to the
// service socket, and its answer. `needs` asks what a service takes, `up` starts it with a lease of its machine.
type muxLine struct {
	Op      string       `json:"op,omitempty"`
	Service string       `json:"service,omitempty"`
	Lease   string       `json:"lease,omitempty"`
	GPUs    []string     `json:"gpus,omitempty"`
	OK      bool         `json:"ok,omitempty"`
	Text    string       `json:"text,omitempty"` // why not
	Needs   *Needs       `json:"needs,omitempty"`
	Info    *ServiceInfo `json:"info,omitempty"`
}

// askMux is led to a mux by a daemon and says one line to it.
func askMux(socket string, connect map[string]any, line muxLine) (*muxLine, error) {
	conn, br, _, err := dshOpen(socket, connect, dshWithin)
	if err != nil {
		return nil, err
	}
	defer conn.Close()
	conn.SetDeadline(time.Now().Add(dshWithin))
	if _, err := conn.Write(append(mustJSON(line), '\n')); err != nil {
		return nil, err
	}
	b, err := br.ReadBytes('\n')
	if err != nil {
		return nil, fmt.Errorf("its mux gave no answer: %w", err)
	}
	var said muxLine
	if err := json.Unmarshal(b, &said); err != nil {
		return nil, fmt.Errorf("the answer of its mux: %w", err)
	}
	if !said.OK {
		return nil, errors.New(said.Text)
	}
	if (line.Op == "needs" && said.Needs == nil) || (line.Op == "up" && said.Info == nil) {
		return nil, fmt.Errorf("its mux answered `%s` without what was asked for", line.Op)
	}
	return &said, nil
}

// handOver gives the lease to the mux of its machine, which starts the service with it.
func (s *Server) handOver(g *grant, name string) (*UpAnswer, error) {
	said, err := askMux(g.socket, map[string]any{"op": "connect", "service": offerName(name)}, muxLine{Op: "up", Service: name, Lease: g.lease, GPUs: g.dies})
	if err != nil {
		s.giveBack(g.lease)
		return nil, notStarted{"not_started", fmt.Sprintf("%s has room, but %v", g.machine, err)}
	}
	return &UpAnswer{ServiceInfo: *said.Info, Host: g.machine}, nil
}

// answerMux takes the line of another machine's mux. It starts nothing without a lease: a lease comes from this
// machine's own daemon, which so decides who may start something here.
func (s *Server) answerMux(nc net.Conn, br *bufio.Reader, from string) {
	say := func(l muxLine) {
		nc.SetWriteDeadline(time.Now().Add(dshWithin))
		nc.Write(append(mustJSON(l), '\n'))
	}
	b, err := br.ReadBytes('\n')
	if err != nil {
		return
	}
	var asked muxLine
	if err := json.Unmarshal(b, &asked); err != nil {
		say(muxLine{Text: "mux cannot read the line: " + err.Error()})
		return
	}
	e := s.svcs[asked.Service]
	switch {
	case e == nil || e.cfg.Needs == nil:
		say(muxLine{Text: fmt.Sprintf("its mux offers no service %q", asked.Service)})
	case asked.Op == "needs":
		say(muxLine{OK: true, Needs: e.cfg.asks()})
	case asked.Op == "up" && asked.Lease != "":
		answer, err := e.upFor(&grant{lease: asked.Lease, dies: asked.GPUs})
		if err != nil {
			say(muxLine{Text: err.Error()})
			return
		}
		s.logf("service %s: up, asked for by %s with lease %s", e.name, from, asked.Lease)
		say(muxLine{OK: true, Info: &answer.ServiceInfo})
	case asked.Op == "up":
		say(muxLine{Text: "its mux starts nothing for another machine without a lease"})
	default:
		say(muxLine{Text: fmt.Sprintf("its mux does not know `%s`", asked.Op)})
	}
}

// upFor starts the service with a lease that another machine's mux was given here.
func (e *Service) upFor(g *grant) (*UpAnswer, error) {
	e.upMu.Lock()
	defer e.upMu.Unlock()
	if e.hasProcess() {
		e.s.giveBack(g.lease)
		g = nil
	}
	return e.upHere(g)
}

// ---- the lease of a running service ------------------------------------------------------------

func (e *Service) hasProcess() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.p != nil
}

func (e *Service) setOffered(offered bool) {
	e.mu.Lock()
	e.offered = offered
	e.mu.Unlock()
}

func (e *Service) isOffered() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.offered
}

// refused keeps why the service was not started where `mux ps` shows it.
func (e *Service) refused(why string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.p == nil {
		e.setStateLocked(e.state, "not started: "+why)
	}
}

// takeNext is the place that `up` was given for the next start, if there is one.
func (e *Service) takeNext() *grant {
	e.mu.Lock()
	defer e.mu.Unlock()
	g := e.next
	e.next = nil
	return g
}

// giveNextBack ends a lease that no start is going to use. The service does not wait for it.
func (e *Service) giveNextBack() {
	if g := e.takeNext(); g != nil {
		go e.s.giveBack(g.lease)
	}
}

// bind ties the lease to the process: from here on it ends with it, however that ends.
func (e *Service) bind(p *proc, g *grant) {
	_, err := e.s.dsh.ask(map[string]any{"op": "bind", "lease": g.lease, "pid": p.pid}, dshWithin)
	var no refusal
	switch {
	case err == nil:
		p.mark("lease %s", g.lease)
	case errors.As(err, &no) && no.code == "no_lease":
		// the room was given to somebody else by now, so the service has to ask again
		if e.isCurrentProc(p) {
			e.fail("the lease ended before the start: " + no.text)
		}
	default:
		if errors.As(err, &no) { // the process has ended already, for example
			e.s.giveBack(g.lease)
		}
		e.mu.Lock()
		if e.grant == g {
			e.grant = &grant{none: err.Error()}
		}
		e.mu.Unlock()
	}
}

// upStatus is the HTTP status for an `up` that failed.
func upStatus(err error) *apiError {
	var no notStarted
	switch {
	case !errors.As(err, &no):
		return &apiError{Status: http.StatusInternalServerError, Type: "server_error", Code: "config_write_failed", Message: err.Error()}
	case no.code == "service_not_found":
		return &apiError{Status: http.StatusNotFound, Type: "invalid_request_error", Code: no.code, Message: no.why}
	}
	return &apiError{Status: http.StatusConflict, Type: "invalid_request_error", Code: no.code, Message: "not started: " + no.why}
}
