package mux

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

// testDsh stands for the dsh daemon of one machine, with the messages of its docs/placement.md. What it says to
// `place` is up to the test. It leads `connect` to the service here that was offered, or to the other daemon.
type testDsh struct {
	t     *testing.T
	name  string
	sock  string
	other *testDsh

	mu     sync.Mutex
	answer func(place map[string]any) map[string]any
	bind   map[string]any // the answer to bind, nil for ok
	said   []map[string]any
	offers map[string]map[string]any
}

type object = map[string]any

func startDsh(t *testing.T, name string) *testDsh {
	t.Helper()
	d := &testDsh{t: t, name: name, sock: filepath.Join(shortDir(t), name+".sock"), offers: map[string]map[string]any{}}
	d.gives(object{"ok": true, "target": name, "here": true, "lease": name + "-00000001", "gpus": []string{}})
	ln, err := net.Listen("unix", d.sock)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go d.serve(c)
		}
	}()
	return d
}

func (d *testDsh) client() *dsh { return &dsh{socket: d.sock, within: 2 * time.Second} }

func (d *testDsh) gives(answer map[string]any) {
	d.mu.Lock()
	d.answer = func(map[string]any) map[string]any { return answer }
	d.mu.Unlock()
}

func (d *testDsh) serve(c net.Conn) {
	defer c.Close()
	br := bufio.NewReader(c)
	line, err := br.ReadBytes('\n')
	if err != nil {
		return
	}
	var m map[string]any
	if err := json.Unmarshal(line, &m); err != nil || m["v"] != 1.0 || m["id"] == nil {
		d.t.Errorf("no message of version 1: %s", line)
		return
	}
	reply := func(a map[string]any) {
		out := object{"v": 1, "id": m["id"]}
		for k, v := range a {
			out[k] = v
		}
		c.Write(append(mustJSON(out), '\n'))
	}
	d.mu.Lock()
	d.said = append(d.said, m)
	answer, bind := d.answer, d.bind
	d.mu.Unlock()
	service, _ := m["service"].(string)
	switch m["op"] {
	case "place":
		if a := answer(m); a != nil {
			reply(a)
		} else {
			io.Copy(io.Discard, br) // a daemon that does not answer
		}
	case "bind":
		if bind == nil {
			bind = object{"ok": true}
		}
		reply(bind)
	case "end":
		reply(object{"ok": true})
	case "offer":
		d.mu.Lock()
		d.offers[service] = m
		d.mu.Unlock()
		reply(object{"ok": true, "service": service})
		br.ReadByte()
		d.mu.Lock()
		delete(d.offers, service)
		d.mu.Unlock()
	case "connect":
		for _, at := range []*testDsh{d, d.other} {
			if at == nil {
				continue
			}
			at.mu.Lock()
			offer := at.offers[service]
			at.mu.Unlock()
			if offer == nil {
				continue
			}
			to, err := net.Dial("unix", offer["socket"].(string))
			if err != nil {
				d.t.Error(err)
				return
			}
			defer to.Close()
			fmt.Fprintln(to, `{"from":"one"}`)
			reply(object{"ok": true, "target": at.name})
			go io.Copy(to, br)
			io.Copy(c, to)
			return
		}
		reply(object{"ok": false, "error": "no_service", "text": "no machine that can be reached offers " + service})
	}
}

// heard is every message with this op, in order.
func (d *testDsh) heard(op string) []map[string]any {
	d.mu.Lock()
	defer d.mu.Unlock()
	var out []map[string]any
	for _, m := range d.said {
		if m["op"] == op {
			out = append(out, m)
		}
	}
	return out
}

func (d *testDsh) waitOffer(service string) {
	d.t.Helper()
	waitFor(d.t, 5*time.Second, "the offer of "+service, func() bool {
		d.mu.Lock()
		defer d.mu.Unlock()
		return d.offers["mux/"+service] != nil
	})
}

// up posts `up` and gives the status and the answer.
func (e *tenv) up(name, query string) (int, map[string]any) {
	e.t.Helper()
	resp := e.post("/v1/services/"+name+"/up"+query, "")
	var m map[string]any
	if err := json.Unmarshal([]byte(readBody(e.t, resp)), &m); err != nil {
		e.t.Fatal(err)
	}
	return resp.StatusCode, m
}

func message(answer map[string]any) string {
	inner, _ := answer["error"].(map[string]any)
	return fmt.Sprint(inner["message"])
}

func (e *tenv) waitLease(name, lease string) ServiceInfo {
	e.t.Helper()
	var in ServiceInfo
	waitFor(e.t, 10*time.Second, name+" up with lease "+lease, func() bool {
		in = e.srv.Service(name).Info()
		return in.State == StateUp && in.Lease == lease
	})
	return in
}

func meminfo(t *testing.T, mib int) string {
	p := filepath.Join(t.TempDir(), "meminfo")
	if err := os.WriteFile(p, []byte(fmt.Sprintf("MemTotal:  99999999 kB\nMemFree: 1 kB\nMemAvailable:   %d kB\n", mib*1024)), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestNeedsParse(t *testing.T) {
	const head = "kind: engine\nctx: 1\ngguf: /models/x.gguf\ncwd: /models\ncommand: [/usr/bin/julia, x.jl]\n"
	parse := func(needs string) (*ServiceConfig, error) {
		return ParseService("s", "/services/s", []byte(head+needs))
	}
	c, err := parse("needs: {memory_mib: 2000, files: [/data/index], gpu: {kind: gfx900, dies: 4, memory_mib: 6707, alone: true}}\n")
	if err != nil {
		t.Fatal(err)
	}
	want := `{"memory_mib":2000,"files":["/data/index","/models/x.gguf","/models"],"programs":["/usr/bin/julia"],` +
		`"gpu":{"kind":"gfx900","dies":4,"memory_mib":6707,"alone":true}}`
	if got := string(mustJSON(c.asks())); got != want {
		t.Errorf("asks for\n%s, want\n%s", got, want)
	}
	if len(c.Needs.Files) != 1 {
		t.Errorf("asking changed the needs: %v", c.Needs.Files)
	}
	if c, err := parse("needs: {gpu: {kind: gfx803}}\n"); err != nil || c.Needs.GPU.Dies != 1 {
		t.Errorf("one die when none is said: %+v %v", c, err)
	}
	if c, err := parse(""); err != nil || c.asks() != nil {
		t.Errorf("no needs: %+v %v", c, err)
	}
	for _, wrong := range []string{"{memory: 2000}", "{gpu: {vram_mib: 1}}", "{memory_mib: -1}", "{gpu: {dies: -2}}", "{memory_mib: many}", "[1]"} {
		if _, err := parse("needs: " + wrong + "\n"); err == nil {
			t.Errorf("%s was taken", wrong)
		}
	}
}

// up asks with the needs, the service starts with the lease and is bound to it; after a crash a new lease is asked for
// on this machine alone.
func TestUpTakesALease(t *testing.T) {
	d := startDsh(t, "one")
	e := startMuxOpts(t, Options{dsh: d.client()}, epSpec{name: "m", scenario: "embed", kind: KindEmbed, restart: "on-failure", down: true,
		needs: &Needs{MemoryMiB: 700, GPU: &GPUNeeds{Kind: "gfx900", Dies: 2, MemoryMiB: 100}}})
	d.waitOffer("m")
	waitFor(t, 5*time.Second, "mux to hear of the offer", e.srv.Service("m").isOffered)
	if status, a := e.up("m", ""); status != 200 {
		t.Fatalf("up: %d %v", status, a)
	}
	in := e.waitLease("m", "one-00000001")
	asked := d.heard("place")
	if len(asked) != 1 {
		t.Fatalf("asked %d times: %v", len(asked), asked)
	}
	if asked[0]["for"] != "mux m" || asked[0]["target"] != nil {
		t.Errorf("place: %v", asked[0])
	}
	needs := asked[0]["needs"].(map[string]any)
	if want := (object{"kind": "gfx900", "dies": 2.0, "memory_mib": 100.0}); needs["memory_mib"] != 700.0 || needs["service"] != "mux/m" || !reflect.DeepEqual(needs["gpu"], any(want)) {
		t.Errorf("needs: %v", needs)
	}
	waitFor(t, 5*time.Second, "bind", func() bool { return len(d.heard("bind")) == 1 })
	if b := d.heard("bind")[0]; b["lease"] != "one-00000001" || b["pid"] != float64(in.PID) {
		t.Errorf("bind: %v, the process is %d", b, in.PID)
	}
	if offer := d.heard("offer")[0]; offer["socket"] != e.dir+"/s.sock" || !reflect.DeepEqual(offer["for"], []any{"one", "two"}) {
		t.Errorf("offer: %v", offer)
	}

	// an `up` while it runs takes no second lease
	if status, _ := e.up("m", ""); status != 200 || len(d.heard("place")) != 1 {
		t.Errorf("up again: %d, %d places", status, len(d.heard("place")))
	}

	d.gives(object{"ok": true, "target": "one", "here": true, "lease": "one-00000002"})
	syscallKill(in.PID)
	e.waitLease("m", "one-00000002")
	if again := d.heard("place")[1]; again["target"] != "local" || again["needs"].(map[string]any)["service"] != nil {
		t.Errorf("after a crash: %v", again)
	}
	e.post("/v1/services/m/down", "").Body.Close()
	if in := e.waitState("m", StateDown, 10*time.Second); in.Lease != "" {
		t.Errorf("down with lease %s", in.Lease)
	}
}

// Without room nothing starts, the caller and `mux ps` get the numbers, and the host file stays as it was.
func TestUpWithoutRoom(t *testing.T) {
	d := startDsh(t, "one")
	const why = "no machine has room for a mux m. one: 812 MiB of memory are left with 0 starts pending and 4096 MiB kept, and 9000 are asked for"
	d.gives(object{"ok": false, "error": "no_room", "text": why, "targets": []any{object{"name": "one", "gpus": []any{object{"id": "0000:04:00.0"}}}}})
	e := startMuxOpts(t, Options{dsh: d.client()}, epSpec{name: "m", scenario: "embed", kind: KindEmbed, down: true, needs: &Needs{MemoryMiB: 9000}})
	host := filepath.Join(e.dir, "mux.yaml")
	os.WriteFile(host, []byte("services:\n  m: {up: false}\n"), 0o644)
	e.srv.cfg.Path = host
	status, a := e.up("m", "")
	if status != http.StatusConflict || message(a) != "not started: "+why {
		t.Errorf("up: %d %v", status, a)
	}
	in := e.srv.Service("m").Info()
	if in.State != StateDown || in.Up || in.Reason != "not started: "+why || in.PID != 0 {
		t.Errorf("after the refusal: %+v", in)
	}
	if b, _ := os.ReadFile(host); !strings.Contains(string(b), "up: false") {
		t.Errorf("the host file says %s", b)
	}
	if e.readOut("dies") != "" {
		t.Error("the service was started")
	}
	d.gives(object{"ok": true, "target": "one", "here": true, "lease": "one-00000003"})
	if status, a := e.up("m", ""); status != 200 {
		t.Fatalf("up with room: %d %v", status, a)
	}
	if in := e.waitLease("m", "one-00000003"); in.Reason != "" {
		t.Errorf("the reason stays: %q", in.Reason)
	}
	if b, _ := os.ReadFile(host); !strings.Contains(string(b), "up: true") {
		t.Errorf("the host file says %s", b)
	}
}

// A service that is wanted up and finds no room is failed with the numbers, and tries again.
func TestWantedUpWithoutRoom(t *testing.T) {
	d := startDsh(t, "one")
	d.gives(object{"ok": false, "error": "no_room", "text": "it has not the 4 free GPU dies that are asked for"})
	e := startMuxOpts(t, Options{dsh: d.client()}, epSpec{name: "m", scenario: "embed", kind: KindEmbed, restart: "on-failure", needs: &Needs{}})
	if in := e.waitState("m", StateFailed, 5*time.Second); in.Reason != "not started: it has not the 4 free GPU dies that are asked for" {
		t.Errorf("reason %q", in.Reason)
	}
	d.gives(object{"ok": true, "target": "one", "here": true, "lease": "one-00000004"})
	e.waitLease("m", "one-00000004")
}

// Without a daemon that gives places a service starts on its own machine and says that it has no lease.
func TestNoDaemon(t *testing.T) {
	old, silent := startDsh(t, "old"), startDsh(t, "silent")
	old.gives(object{"ok": false, "error": "unknown_op", "text": "there is no op place"}) // as dsh answered before it had one
	silent.gives(nil)
	for _, c := range []struct {
		name string
		dsh  *dsh
		want string
	}{
		{"none", nil, "dsh: dial unix"},
		{"older", old.client(), "dsh: there is no op place"},
		{"silent", &dsh{socket: silent.sock, within: 200 * time.Millisecond}, "dsh: no answer within 200ms"},
	} {
		t.Run(c.name, func(t *testing.T) {
			e := startMuxOpts(t, Options{dsh: c.dsh, meminfo: meminfo(t, 5000)},
				epSpec{name: "wanted", scenario: "embed", kind: KindEmbed, needs: &Needs{MemoryMiB: 4000}},
				epSpec{name: "asked", scenario: "embed", kind: KindEmbed, down: true, needs: &Needs{MemoryMiB: 4000}},
				epSpec{name: "says-nothing", scenario: "embed", kind: KindEmbed})
			if status, a := e.up("asked", ""); status != 200 {
				t.Fatalf("up: %d %v", status, a)
			}
			for _, name := range []string{"wanted", "asked"} {
				if in := e.waitState(name, StateUp, 10*time.Second); in.Lease != "" || !strings.HasPrefix(in.NoLease, c.want) {
					t.Errorf("%s: lease %q, none because %q, want %q", name, in.Lease, in.NoLease, c.want)
				}
			}
			if in := e.waitState("says-nothing", StateUp, 10*time.Second); in.NoLease != "" {
				t.Errorf("a service without needs: %q", in.NoLease)
			}
			if status, a := e.up("asked", "?on=two"); status != http.StatusConflict || !strings.Contains(message(a), c.want) {
				t.Errorf("up on another machine: %d %v", status, a)
			}
		})
	}
}

// What this machine lacks it says itself when nobody gives places.
func TestLacking(t *testing.T) {
	const v340 = "038000 1002:6864"
	here := cardsOn(t, "030000 1002:699f", v340, v340)
	for at, used := range map[string]int{"0000:01:00.0": 0, "0000:02:00.0": 7000} {
		for name, mib := range map[string]int{"mem_info_vram_total": 8176, "mem_info_vram_used": used} {
			os.WriteFile(filepath.Join(here.bus, at, name), []byte(fmt.Sprintln(mib<<20)), 0o644)
		}
	}
	const two = "2x Radeon Pro V340"
	needs := func(mib int, gpu *GPUNeeds, files ...string) *Needs {
		return &Needs{MemoryMiB: mib, GPU: gpu, Files: files}
	}
	for _, c := range []struct {
		name, device string
		needs        *Needs
		want         string
	}{
		{"fits", two, needs(5000, &GPUNeeds{Dies: 2, MemoryMiB: 1000}), ""},
		{"memory", "CPU", needs(5001, nil), "5000 MiB of memory are available, and 5001 are asked for"},
		{"a card that is busy", two, needs(0, &GPUNeeds{Dies: 2, MemoryMiB: 1177}),
			"1 of 2 dies have 1177 MiB of graphics memory free: 0000:01:00.0 has 8176 of 8176 MiB, 0000:02:00.0 has 1176 of 8176 MiB"},
		{"more dies than cards", two, needs(0, &GPUNeeds{Dies: 4}), "missing: " + two + "; here: 1x Radeon 540/540X/550/550X / RX 540X/550/550X, 2x Radeon Pro V340/Instinct MI25x2"},
		{"a card that is gone, without needs", "Tesla M60", nil, "missing: Tesla M60; here: 1x Radeon 540/540X/550/550X / RX 540X/550/550X, 2x Radeon Pro V340/Instinct MI25x2"},
		{"a card whose driver says nothing", "Radeon RX 550", needs(0, &GPUNeeds{Dies: 1, MemoryMiB: 99999}), ""},
		{"a file", "", needs(0, nil, "/nowhere/x.gguf"), "stat /nowhere/x.gguf: no such file or directory"},
		{"two reasons", "", needs(6000, nil, "/nowhere/x.gguf"), "stat /nowhere/x.gguf: no such file or directory; 5000 MiB of memory are available, and 6000 are asked for"},
	} {
		t.Run(c.name, func(t *testing.T) {
			e := startMuxOpts(t, Options{cards: here, meminfo: meminfo(t, 5000)},
				epSpec{name: "m", scenario: "embed", kind: KindEmbed, device: c.device, down: true, needs: c.needs})
			status, a := e.up("m", "")
			if c.want == "" {
				if status != 200 {
					t.Fatalf("%d %v", status, a)
				}
				e.waitState("m", StateUp, 10*time.Second)
				return
			}
			if in := e.srv.Service("m").Info(); status != http.StatusConflict || message(a) != "not started: "+c.want || in.Reason != "not started: "+c.want || in.PID != 0 {
				t.Errorf("%d %v\nstate %s, reason %q\nwant %q", status, a, in.State, in.Reason, c.want)
			}
		})
	}
}

// dsh picks another machine: its mux starts the service with the lease, and nothing starts here.
func TestUpOnAnotherMachine(t *testing.T) {
	one, two := startDsh(t, "one"), startDsh(t, "two")
	one.other = two
	one.gives(object{"ok": true, "target": "two", "here": false, "lease": "two-0000000a", "gpus": []string{}, "socket": two.sock})
	spec := epSpec{name: "m", scenario: "embed", kind: KindEmbed, down: true, needs: &Needs{MemoryMiB: 10}}
	only := epSpec{name: "only-two", scenario: "embed", kind: KindEmbed, down: true, needs: &Needs{MemoryMiB: 20}}
	here := startMuxOpts(t, Options{dsh: one.client()}, spec)
	there := startMuxOpts(t, Options{dsh: two.client()}, spec, only)
	one.waitOffer("m")
	two.waitOffer("m")
	two.waitOffer("only-two")

	status, a := here.up("m", "")
	if status != 200 || a["host"] != "two" || a["up"] != true {
		t.Fatalf("up: %d %v", status, a)
	}
	in := there.waitLease("m", "two-0000000a")
	waitFor(t, 5*time.Second, "bind", func() bool { return len(two.heard("bind")) == 1 })
	if b := two.heard("bind")[0]; b["lease"] != "two-0000000a" || b["pid"] != float64(in.PID) {
		t.Errorf("bind there: %v", b)
	}
	if n := len(two.heard("place")); n != 0 {
		t.Errorf("the other mux asked for %d more places", n)
	}
	if in := here.srv.Service("m").Info(); in.Up || in.State != StateDown || in.PID != 0 {
		t.Errorf("here: %+v", in)
	}

	// it runs there already: the second lease goes back
	one.gives(object{"ok": true, "target": "two", "here": false, "lease": "two-0000000b", "socket": two.sock})
	if status, a := here.up("m", "?on=two"); status != 200 || a["host"] != "two" {
		t.Errorf("up again: %d %v", status, a)
	}
	if got := one.heard("place")[1]["target"]; got != "two" {
		t.Errorf("target %v", got)
	}
	waitFor(t, 5*time.Second, "the spare lease to go back", func() bool { ends := two.heard("end"); return len(ends) == 1 && ends[0]["lease"] == "two-0000000b" })
	if again := there.srv.Service("m").Info(); again.PID != in.PID || again.Lease != "two-0000000a" {
		t.Errorf("there: %+v", again)
	}

	// a service that this mux does not have: the other one says what it needs
	one.gives(object{"ok": true, "target": "two", "here": false, "lease": "two-0000000c", "socket": two.sock})
	if status, a := here.up("only-two", ""); status != 200 || a["host"] != "two" {
		t.Fatalf("up of a service of another machine: %d %v", status, a)
	}
	if needs := one.heard("place")[2]["needs"].(map[string]any); needs["memory_mib"] != 20.0 || needs["service"] != "mux/only-two" {
		t.Errorf("needs of the other machine: %v", needs)
	}
	there.waitLease("only-two", "two-0000000c")
	if status, a := here.up("nobody-has-it", ""); status != http.StatusNotFound || !strings.Contains(message(a), "no machine that can be reached offers mux/nobody-has-it") {
		t.Errorf("unknown everywhere: %d %v", status, a)
	}
}

// Another machine starts nothing here without a lease of this one's daemon.
func TestOtherMachineNeedsALease(t *testing.T) {
	d := startDsh(t, "one")
	e := startMuxOpts(t, Options{dsh: d.client()}, epSpec{name: "m", scenario: "embed", kind: KindEmbed, down: true, needs: &Needs{}},
		epSpec{name: "private", scenario: "embed", kind: KindEmbed, down: true})
	d.waitOffer("m")
	connect := func() map[string]any { return object{"op": "connect", "service": "mux/m"} }
	if _, err := askMux(d.sock, connect(), muxLine{Op: "up", Service: "m"}); err == nil || !strings.Contains(err.Error(), "without a lease") {
		t.Errorf("up without a lease: %v", err)
	}
	if _, err := askMux(d.sock, connect(), muxLine{Op: "up", Service: "private", Lease: "one-1"}); err == nil || !strings.Contains(err.Error(), "offers no service") {
		t.Errorf("up of a service that is not offered: %v", err)
	}
	if _, err := askMux(d.sock, connect(), muxLine{Op: "down", Service: "m"}); err == nil {
		t.Error("down was taken")
	}
	// a lease that the daemon does not know starts nothing that stays
	d.mu.Lock()
	d.bind = object{"ok": false, "error": "no_lease", "text": "there is no lease one-made-up"}
	d.mu.Unlock()
	if _, err := askMux(d.sock, connect(), muxLine{Op: "up", Service: "m", Lease: "one-made-up"}); err != nil {
		t.Fatal(err)
	}
	if in := e.waitState("m", StateFailed, 10*time.Second); !strings.Contains(in.Reason, "there is no lease one-made-up") || in.PID != 0 {
		t.Errorf("%+v", in)
	}
}

// The service sees the dies of its lease and no other, whatever its maker calls them.
func TestDieEnv(t *testing.T) {
	dir := t.TempDir()
	c := cardsOn(t)
	c.kfd, c.nv = filepath.Join(dir, "nodes"), filepath.Join(dir, "gpus")
	write := func(path, text string) {
		os.MkdirAll(filepath.Dir(path), 0o755)
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	node := func(n int, simds, location, unique uint64) {
		write(filepath.Join(c.kfd, fmt.Sprint(n), "properties"), fmt.Sprintf("cpu_cores_count 0\nsimd_count %d\nlocation_id %d\ndomain 0\nunique_id %d\n", simds, location, unique))
	}
	node(0, 0, 0, 0)
	node(2, 32, 0x0400, 0)
	node(10, 224, 0x4300, 0x021508a5025618e4) // after 2, though its name sorts before
	write(filepath.Join(c.nv, "0000:01:00.0", "information"), "Model: \t\t NVIDIA GeForce RTX 2050\nGPU UUID: \t GPU-5cdb\nBus Type: \t PCIe\n")
	for _, one := range []struct {
		leased []string
		want   map[string]string
	}{
		{nil, map[string]string{}},
		{[]string{"0000:43:00.0"}, map[string]string{"DSH_GPUS": "0000:43:00.0", "ROCR_VISIBLE_DEVICES": "GPU-021508a5025618e4"}},
		{[]string{"0000:43:00.0", "0000:04:00.0"}, map[string]string{"DSH_GPUS": "0000:43:00.0,0000:04:00.0", "ROCR_VISIBLE_DEVICES": "0,GPU-021508a5025618e4"}},
		{[]string{"0000:01:00.0"}, map[string]string{"DSH_GPUS": "0000:01:00.0", "CUDA_VISIBLE_DEVICES": "GPU-5cdb"}},
	} {
		if got := c.dieEnv(one.leased); !reflect.DeepEqual(got, one.want) {
			t.Errorf("%v: %v, want %v", one.leased, got, one.want)
		}
	}

	d := startDsh(t, "one")
	d.gives(object{"ok": true, "target": "one", "here": true, "lease": "one-00000005", "gpus": []string{"0000:43:00.0"}})
	e := startMuxOpts(t, Options{dsh: d.client(), cards: c}, epSpec{name: "m", scenario: "embed", kind: KindEmbed, needs: &Needs{GPU: &GPUNeeds{Dies: 1}},
		extraEnv: map[string]string{"CUDA_VISIBLE_DEVICES": "from service.yaml"}})
	e.waitLease("m", "one-00000005")
	if got := e.readOut("dies"); got != "0000:43:00.0|GPU-021508a5025618e4|from service.yaml\n" {
		t.Errorf("the service was given %q", got)
	}
}
