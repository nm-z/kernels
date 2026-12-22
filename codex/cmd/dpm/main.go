// The one check that every engine passes: go run ./cmd/dpm -model qwen3.8-27b -dies 4 -out DIR (in codex).
// Codex asks the engine twice, and the second request is cancelled. Around each, every die is in its lowest power
// state, during it in its highest, and Codex's screen shows the progress. All of it takes under 4 minutes.
// The engine must publish its runs' dpm events. See codex/PROTOCOL.md.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

type obj = map[string]any

func check(e error) {
	if e != nil {
		panic(e)
	}
}

func require(ok bool, msg string) {
	if !ok {
		panic(msg)
	}
}

type desktop struct {
	cmd          *exec.Cmd
	in           io.WriteCloser
	dec          *json.Decoder
	id           int
	session, dir string
}

func (d *desktop) send(method string, params obj, notify bool) obj {
	d.id++
	req := obj{"jsonrpc": "2.0", "method": method, "params": params}
	if !notify {
		req["id"] = d.id
	}
	check(json.NewEncoder(d.in).Encode(req))
	if notify {
		return nil
	}
	for {
		var res obj
		check(d.dec.Decode(&res))
		if res["id"] != float64(d.id) {
			continue
		}
		if res["error"] != nil {
			panic(res["error"])
		}
		return res["result"].(obj)
	}
}

func (d *desktop) call(tool string, args obj) obj {
	if d.session != "" {
		args["session_id"] = d.session
	}
	r := d.send("tools/call", obj{"name": tool, "arguments": args}, false)
	if r["isError"] == true {
		panic(r["content"])
	}
	data, _ := r["structuredContent"].(obj)
	return data
}

func (d *desktop) close() {
	defer d.cmd.Wait()
	defer d.in.Close()
	if d.session != "" {
		d.call("session_stop", obj{})
	}
}

func start(ctx context.Context, home string) *desktop {
	cmd := exec.CommandContext(ctx, "kwin-mcp", "--no-viewer")
	cmd.Env = append(os.Environ(), "HOME="+home, "XDG_CONFIG_HOME="+home+"/.config", "XDG_STATE_HOME="+home+"/.local/state",
		"XDG_DATA_HOME="+home+"/.local/share", "XDG_CACHE_HOME="+home+"/.cache", "KDEHOME="+home+"/.kde")
	in, e := cmd.StdinPipe()
	check(e)
	cmd.Cancel = in.Close // at the deadline kwin-mcp ends its session itself
	cmd.WaitDelay = 5 * time.Second
	out, e := cmd.StdoutPipe()
	check(e)
	cmd.Stderr = os.Stderr
	check(cmd.Start())
	return &desktop{cmd: cmd, in: in, dec: json.NewDecoder(out)}
}

func (d *desktop) open() {
	d.send("initialize", obj{"protocolVersion": "2025-06-18", "capabilities": obj{}, "clientInfo": obj{"name": "kernel-dpm", "version": "1"}}, false)
	d.send("notifications/initialized", obj{}, true)
	r := d.call("session_start", obj{"width": 1360, "height": 760, "window_mode": "maximized", "security_keys": []string{}})
	d.session = r["session_id"].(string)
	d.dir = r["host_shared_dir"].(string)
	require(regexp.MustCompile("^(/[A-Za-z0-9._-]+)+/kwin-mcp-[0-9]+-[0-9]+$").MatchString(d.dir), "unexpected kwin-mcp session directory")
}

func (d *desktop) picture(path string) {
	d.call("screenshot", obj{"include_cursor": false})
	png, e := os.ReadFile(filepath.Join(d.dir, "screenshot.png"))
	check(e)
	check(os.WriteFile(path, png, 0600))
}

func (d *desktop) launch(model, effort, base, catalog, codex string) {
	b, e := os.ReadFile(catalog)
	check(e)
	var cat struct{ Models []obj }
	check(json.Unmarshal(b, &cat))
	var spec obj
	for _, m := range cat.Models {
		if m["slug"] == "auto" {
			spec = m
			break
		}
	}
	require(spec != nil, "Codex's model catalog has no auto entry")
	spec["slug"] = model
	spec["display_name"] = model
	spec["description"] = "Local kernel"
	spec["model_messages"] = obj{"instructions_template": "Answer directly. Do not use tools."}
	spec["default_reasoning_level"] = effort
	spec["supported_reasoning_levels"] = []obj{{"effort": effort, "description": "For the measurement"}}
	spec["include_skills_usage_instructions"] = false
	spec["include_plugin_usage_instructions"] = false
	b, e = json.Marshal(obj{"models": []obj{spec}})
	check(e)
	c := d.dir + "/client"
	check(os.MkdirAll(c+"/run", 0700))
	check(os.MkdirAll(d.dir+"/sample", 0700))
	check(os.WriteFile(c+"/models.json", b, 0600))
	// Without the tools that the answer does not need, the request fits an engine that holds 4,096 positions.
	// codex_tui is the group of tools that Codex's own screen adds.
	conf := fmt.Sprintf(`model = %q
model_provider = "mux"
model_catalog_json = %q
check_for_update_on_startup = false
approval_policy = "never"
sandbox_mode = "read-only"
web_search = "disabled"
include_permissions_instructions = false
[features]
goals = false
multi_agent = false
plugins = false
view_image = false
[skills]
include_instructions = false
bundled = { enabled = false }
[mcp_servers.codex_tui]
command = "true"
enabled = false
[model_providers.mux]
name = "mux"
base_url = %q
wire_api = "responses"
supports_websockets = false
requires_openai_auth = false
request_max_retries = 0
stream_max_retries = 0
stream_idle_timeout_ms = 220000
first_output_timeout_ms = 220000
[projects."/sample"]
trust_level = "trusted"
`, model, c+"/models.json", base+"/v1")
	check(os.WriteFile(c+"/config.toml", []byte(conf), 0600))
	// The terminal sees an empty project and a fresh Codex home. No account,
	// project files, production daemon or external tool services are mounted.
	// The large letters are for the OCR, which misreads digits at Konsole's own size.
	cmd := fmt.Sprintf("konsole -p Font=monospace,16 --hold --nofork -e /usr/bin/env -i PATH=/usr/bin TERM=xterm-256color LANG=C.UTF-8 "+
		"USER=codex LOGNAME=codex SHELL=/bin/bash HOME=%[1]s CODEX_HOME=%[1]s XDG_RUNTIME_DIR=%[1]s/run "+
		"/usr/bin/bwrap --die-with-parent --new-session --unshare-pid --unshare-ipc --ro-bind /usr /usr --ro-bind /etc /etc "+
		"--symlink usr/lib /lib --symlink usr/lib /lib64 --symlink usr/bin /bin --dev /dev --proc /proc --tmpfs /tmp "+
		"--bind %[1]s %[1]s --ro-bind %[2]s/sample /sample --ro-bind %[3]s /codex --chdir /sample /codex --no-daemon -C /sample", c, d.dir, codex)
	d.call("launch_app", obj{"command": cmd, "expect_window": true, "window_timeout_seconds": 10})
}

func ocr(ctx context.Context, path string) string {
	cmd := exec.CommandContext(ctx, "tesseract", path, "stdout", "--psm", "6")
	cmd.Env = append(os.Environ(), "OMP_THREAD_LIMIT=1")
	b, e := cmd.Output()
	check(e)
	return string(b)
}

type sample struct {
	Run, Phase, Error string
	Dies, Force       []string
	Sclk, Top         []*int
	Time              string
}
type event struct {
	Service, Run, Response, Status, Event, Time string
	Data                                        sample
	at                                          time.Time
}
type progress struct {
	Type, Phase string
	Response    struct{ ID string }
	Prefill     struct{ Done, Total int }
	Decode      struct{ Tokens int }
}

type audit struct {
	sync.Mutex
	model   string
	asked   string
	events  []event
	resp    string
	live    []progress
	failure error
	updates chan struct{}
}

func (a *audit) fail(e error) {
	a.Lock()
	defer a.Unlock()
	if a.failure == nil {
		a.failure = e
	}
	a.changed()
}

func (a *audit) listen(body io.ReadCloser) {
	defer body.Close()
	lines := bufio.NewScanner(body)
	lines.Buffer(nil, 4<<20)
	var kind string
	for lines.Scan() {
		line := lines.Text()
		if strings.HasPrefix(line, "event: ") {
			kind = line[7:]
			continue
		}
		if !strings.HasPrefix(line, "data: ") || kind != "service.event" && kind != "run.start" && kind != "run.end" {
			continue
		}
		var e event
		if json.Unmarshal([]byte(line[6:]), &e) != nil || e.Service != a.model {
			continue
		}
		if kind == "service.event" && e.Event != "dpm" {
			continue
		}
		a.Lock()
		e.at = time.Now()
		e.Data.Time = e.Time
		a.events = append(a.events, e)
		a.changed()
		a.Unlock()
	}
	if lines.Err() != nil {
		a.fail(lines.Err())
	} else {
		a.fail(errors.New("mux event stream closed"))
	}
}

func (a *audit) changed() {
	select {
	case a.updates <- struct{}{}:
	default:
	}
}

// ask makes text the one prompt that is let through, and forgets the request before it.
func (a *audit) ask(text string) {
	a.Lock()
	defer a.Unlock()
	a.asked, a.resp, a.live = text, "", nil
}

type message struct {
	Role    string
	Content []struct{ Text string }
}

// asks says whether the conversation ends with the prompt.
func asks(input []message, prompt string) bool {
	last := ""
	for _, m := range input {
		if m.Role == "user" && len(m.Content) > 0 {
			last = m.Content[len(m.Content)-1].Text
		}
	}
	return strings.TrimSpace(last) == strings.TrimSpace(prompt)
}

// Only the measurement prompts go to the local engine. Codex can send an
// unrelated request to generate the conversation title.
func (a *audit) forward(base string, w http.ResponseWriter, r *http.Request) {
	if r.Method != "POST" || r.URL.Path != "/v1/responses" {
		http.NotFound(w, r)
		return
	}
	body, e := io.ReadAll(io.LimitReader(r.Body, 4<<20))
	if e != nil {
		a.fail(e)
		return
	}
	var request struct {
		Model string
		Input []message
	}
	if json.Unmarshal(body, &request) != nil {
		http.Error(w, "invalid request", 400)
		return
	}
	a.Lock()
	asked := a.asked
	a.Unlock()
	if request.Model != a.model || !asks(request.Input, asked) {
		http.Error(w, "only accepting the measurement prompt", http.StatusBadRequest)
		return
	}
	req, e := http.NewRequestWithContext(r.Context(), "POST", base+"/v1/responses", bytes.NewReader(body))
	if e != nil {
		a.fail(e)
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	resp, e := http.DefaultClient.Do(req)
	if e != nil {
		a.fail(e)
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		a.fail(fmt.Errorf("mux responses HTTP %d", resp.StatusCode))
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	lines := bufio.NewScanner(resp.Body)
	lines.Buffer(nil, 8<<20)
	for lines.Scan() {
		line := lines.Text()
		if strings.HasPrefix(line, "data: ") {
			var p progress
			if json.Unmarshal([]byte(line[6:]), &p) == nil {
				a.Lock()
				switch p.Type {
				case "response.created":
					if a.resp != "" {
						a.failure = errors.New("more than one Codex response")
					}
					a.resp = p.Response.ID
				case "response.failed":
					a.failure = errors.New("Codex response failed")
				case "response.ai_mux.stats":
					if p.Prefill.Done > 0 || p.Decode.Tokens > 0 {
						a.live = append(a.live, p)
					}
				}
				a.changed()
				a.Unlock()
			}
		}
		if _, e := fmt.Fprintln(w, line); e != nil {
			return
		}
		if line == "" {
			w.(http.Flusher).Flush()
		}
	}
	if lines.Err() != nil && r.Context().Err() == nil {
		a.fail(lines.Err())
	}
}

type state struct {
	run, status string
	samples     []sample
	trace       []progress
	end         time.Time
}

func (a *audit) current() state {
	a.Lock()
	defer a.Unlock()
	check(a.failure)
	s := state{}
	if a.resp == "" {
		return s
	}
	for _, e := range a.events {
		if e.Response == a.resp && e.Run != "" {
			s.run = e.Run
		}
	}
	if s.run == "" {
		return s
	}
	s.trace = append(s.trace, a.live...)
	for _, e := range a.events {
		if e.Event == "dpm" && e.Data.Run == s.run {
			s.samples = append(s.samples, e.Data)
			if e.Data.Phase == "after" {
				s.end = e.at
			}
		}
		if e.Run == s.run && e.Response == a.resp && e.Status != "" {
			s.status = e.Status
		}
	}
	return s
}
func (s state) validate(n int, complete bool) {
	phase := ""
	seen := map[string]bool{}
	for _, p := range s.samples {
		require(p.Error == "", p.Error)
		require(len(p.Dies) == n && len(p.Force) == n && len(p.Sclk) == n && len(p.Top) == n, "incomplete die measurements")
		switch p.Phase {
		case "before":
			require(phase == "", "unexpected initial sample")
		case "launch":
			require(phase == "before", "missing idle state before launch")
		case "running":
			require(phase == "launch" || phase == "running", "no measurement before dispatch")
		case "after":
			require(phase == "running", "missing running state")
		default:
			panic("unknown DPM phase")
		}
		phase = p.Phase
		for i, bdf := range p.Dies {
			require(p.Sclk[i] != nil && p.Top[i] != nil && *p.Top[i] > 0, "missing clock levels for "+bdf)
			clock, top := *p.Sclk[i], *p.Top[i]
			read := fmt.Sprintf("%s %s: %s sclk %d of %d", bdf, phase, p.Force[i], clock, top)
			require(bdf != "" && bdf == s.samples[0].Dies[i], "die list changed")
			if phase == "before" {
				require(!seen[bdf], "duplicate die "+bdf)
				seen[bdf] = true
			}
			switch phase {
			case "before", "after":
				require(p.Force[i] == "auto" && clock == 0, read)
			case "launch": // the clock is on its way up
				require(p.Force[i] == "high", read)
			case "running":
				require(p.Force[i] == "high" && clock == top, read)
			}
		}
	}
	if complete {
		require(phase == "after", "missing engine DPM measurements or cleanup")
	}
}

var speed = regexp.MustCompile(`(?i)\b(?:prefill\s+([0-9]+)\s*/\s*([0-9]+)|decode\s+([0-9]+)\s+tok\b)`)

// digits undoes how Tesseract reads a slashed zero, and Codex's grouping.
var digits = strings.NewReplacer(",", "", "@", "0", "©", "0", "®", "0")

func matches(text string, live []progress) bool {
	for _, m := range speed.FindAllStringSubmatch(digits.Replace(text), -1) {
		for _, p := range live {
			if p.Phase == "prefill" && p.Prefill.Done > 0 && m[1] == strconv.Itoa(p.Prefill.Done) && m[2] == strconv.Itoa(p.Prefill.Total) {
				return true
			}
			if p.Phase == "decode" && p.Decode.Tokens > 0 && m[3] == strconv.Itoa(p.Decode.Tokens) {
				return true
			}
		}
	}
	return false
}
func get(ctx context.Context, path string) io.ReadCloser {
	r, e := http.NewRequestWithContext(ctx, "GET", path, nil)
	check(e)
	resp, e := http.DefaultClient.Do(r)
	check(e)
	require(resp.StatusCode == 200, fmt.Sprintf("mux returned HTTP %d for %s", resp.StatusCode, path))
	return resp.Body
}

// lowest is the least reasoning the engine offers.
func lowest(efforts []string) string {
	for _, e := range []string{"none", "minimal", "low", "medium", "high", "xhigh"} {
		if slices.Contains(efforts, e) {
			return e
		}
	}
	panic("the engine offers no reasoning effort that Codex knows")
}

// Codex shows the progress until the answer's first letters arrive. The first prompt is long enough
// to be seen in the prefill at up to about 1,000 tok/s; a faster engine is asked with an effort that reasons,
// and seen in the decode. Together with Codex's own part it takes under 3,000 positions. The second
// goes on in the same conversation.
var requests = []struct{ name, prompt, shown, status string }{
	{"finished", "Ignore the letters. Count from 1 to 200. " + strings.Repeat("x y z ", 400), "pasted", "done"},
	{"cancelled", "Once more: count from 1 to 200.", "once more", "cancelled"},
}

type observation struct {
	Request, Run, Status string
	Dies                 []sample
	Stats                []progress
}

// request types one prompt into Codex and follows its run to the end: a picture before it, one whose
// progress is the run's own, and one after it. A run that is to be cancelled gets Escape once its progress was seen.
func (d *desktop) request(ctx context.Context, a *audit, n int, name, prompt, shown, status string, output func(string) string) observation {
	a.ask(prompt)
	d.call("clipboard_write", obj{"target": "session", "text": prompt})
	d.call("keyboard_key", obj{"key": "ctrl+shift+v"})
	ready := time.Now().Add(8 * time.Second)
	for {
		d.picture(output(name + "-before.png"))
		if strings.Contains(strings.ToLower(ocr(ctx, output(name+"-before.png"))), shown) {
			break
		}
		require(time.Now().Before(ready), "Codex did not receive the isolated prompt")
	}
	d.call("keyboard_key", obj{"key": "Return"})
	var captured time.Time
	startTimeout := time.After(20 * time.Second)
	lastRead := 0
	for {
		select {
		case <-ctx.Done():
			panic("request deadline exceeded")
		case <-startTimeout:
			if a.current().run == "" {
				d.picture(output(name + "-startup.png"))
				panic("no matching mux run")
			}
		case <-a.updates:
		}
		s := a.current()
		if s.run == "" {
			continue
		}
		if s.status != "" {
			// Codex takes the next prompt once its screen no longer offers to interrupt this one
			ready := time.Now().Add(8 * time.Second)
			for {
				d.picture(output(name + "-after.png"))
				if !strings.Contains(strings.ToLower(ocr(ctx, output(name+"-after.png"))), "to interrupt") {
					break
				}
				require(time.Now().Before(ready), "Codex still shows the run after its end")
			}
			seen := observation{name, s.run, s.status, s.samples, s.trace}
			data, e := json.MarshalIndent(seen, "", "\t")
			check(e)
			check(os.WriteFile(output(name+".json"), data, 0600))
			s.validate(n, true)
			require(s.status == status, "unexpected run status "+s.status)
			require(!captured.IsZero() && captured.Before(s.end), "no matching Codex progress frame during the run")
			return seen
		}
		s.validate(n, false)
		if !captured.IsZero() || len(s.samples) < 3 || !s.end.IsZero() || len(s.trace) == lastRead {
			continue
		}
		lastRead = len(s.trace)
		d.picture(output(name + "-during.png"))
		at := time.Now()
		text := ocr(ctx, output(name+"-during.png"))
		check(os.WriteFile(output(name+"-during.txt"), []byte(text), 0600))
		if matches(text, a.current().trace) {
			captured = at
			if status == "cancelled" {
				d.call("keyboard_key", obj{"key": "Escape"})
			}
		}
	}
}

func run() {
	began := time.Now()
	base := flag.String("mux", "http://127.0.0.1:18100", "mux base URL")
	model := flag.String("model", "", "registered local engine")
	count := flag.Int("dies", 0, "expected number of dies")
	dir := flag.String("out", "", "new evidence directory")
	home, e := os.UserHomeDir()
	check(e)
	catalog := flag.String("catalog", filepath.Join(home, ".codex/model-catalogs/all-visible.json"), "model catalog")
	effort := flag.String("effort", "", "reasoning effort (default: the engine's lowest)")
	codex := flag.String("codex", "codex", "Codex program that shows mux's progress")
	flag.Parse()
	require(*model != "" && *dir != "" && *count > 0, "need -model, -dies and -out")
	u, e := url.Parse(*base)
	check(e)
	require(u.Scheme == "http" && u.User == nil && u.Host != "" && u.Path == "" && u.RawQuery == "" && u.Fragment == "", "use the mux HTTP origin")
	program, e := exec.LookPath(*codex)
	check(e)
	program, e = filepath.EvalSymlinks(program)
	check(e)
	program, e = filepath.Abs(program)
	check(e)
	ctx, cancel := context.WithTimeout(context.Background(), 230*time.Second)
	defer cancel()
	check(os.Mkdir(*dir, 0700))
	output := func(name string) string { return filepath.Join(*dir, name) }
	var catalogResp struct {
		Data []struct {
			ID, Kind string
			Efforts  []string
		}
	}
	conn := get(ctx, *base+"/v1/models")
	check(json.NewDecoder(conn).Decode(&catalogResp))
	conn.Close()
	engine := false
	for _, m := range catalogResp.Data {
		if m.ID == *model && m.Kind == "engine" {
			engine = true
			if *effort == "" {
				*effort = lowest(m.Efforts)
			}
			require(slices.Contains(m.Efforts, *effort), "the engine does not offer the effort "+*effort)
		}
	}
	require(engine, "requested model is not a local mux engine")
	dhome, e := os.MkdirTemp(*dir, ".isolated-")
	check(e)
	dhome, e = filepath.Abs(dhome)
	check(e)
	defer os.RemoveAll(dhome)
	d := start(ctx, dhome)
	defer d.close()
	d.open()
	a := &audit{model: *model, updates: make(chan struct{}, 1)}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { a.forward(*base, w, r) }))
	defer srv.Close()
	defer srv.CloseClientConnections()
	d.launch(*model, *effort, srv.URL, *catalog, program)
	ready := time.Now().Add(18 * time.Second)
	for {
		d.picture(output("start.png"))
		screen := strings.ToLower(ocr(ctx, output("start.png")))
		if strings.Contains(screen, "codex") && (strings.Contains(screen, "do anything") || strings.Contains(screen, "shortcuts")) {
			break
		}
		require(time.Now().Before(ready), "Codex did not reach its input screen")
		time.Sleep(250 * time.Millisecond)
	}
	go a.listen(get(ctx, *base+"/v1/events"))
	for _, q := range requests {
		o := d.request(ctx, a, *count, q.name, q.prompt, q.shown, q.status, output)
		fmt.Println(*model, o.Run, o.Status, len(o.Dies), "readings", time.Since(began).Round(time.Millisecond))
	}
}
func main() {
	defer func() {
		if e := recover(); e != nil {
			fmt.Fprintln(os.Stderr, "DPM check failed:", e)
			os.Exit(1)
		}
	}()
	run()
}
