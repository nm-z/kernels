package mux

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"
)

// fakeDecide: free decision models. Scenarios: decide (the first source is at its limit, the second answers every
// question with its first choice), decide_short (leaves one answer out), decide_err, decide_hang (waits for a cancel).
func fakeDecide(sc string) {
	f := newFakeSvc()
	f.register(map[string]any{"kind": "decide", "slots": 2})
	f.send(map[string]any{"op": "models", "models": []string{"best", "second"}})
	for {
		m, line := f.read()
		switch m["op"] {
		case "error":
			f.note("refused", fmt.Sprint(m["message"]))
			os.Exit(3)
		case "cancel":
			f.note("cancel", fmt.Sprint(m["id"])+"\n")
		case "run":
			f.note("decide.runs", string(line))
			id := m["id"]
			if sc == "decide_hang" {
				continue
			}
			if sc == "decide_err" {
				f.send(map[string]any{"op": "error", "id": id, "message": "no source is free before 4:00 PM"})
				continue
			}
			failed := []string{"best: at its limit"}
			f.send(map[string]any{"op": "route", "id": id, "trying": []string{"second"}, "failed": failed})
			answers := map[string]any{}
			for key := range m["questions"].(map[string]any) {
				if sc == "decide_short" && key == "b" {
					continue
				}
				answers[key] = map[string]any{"type": "choice", "choice": "yes", "source": "second"}
			}
			f.send(map[string]any{"op": "answers", "id": id, "answers": answers, "sources": []string{"second"}, "failed": failed})
		}
	}
}

func startDecide(t *testing.T, scenario string) *tenv {
	e := startMux(t, epSpec{name: "decide", scenario: scenario, kind: KindDecide}, epSpec{name: "emb", scenario: "embed", kind: KindEmbed})
	e.waitState("decide", StateUp, 10*time.Second)
	e.waitState("emb", StateUp, 10*time.Second)
	return e
}

const twoQuestions = `"state":"[0] It is raining.","questions":{
	"a":{"type":"choice","instructions":"Is it wet?","criteria":{"yes":"It is.","no":"It is not."}},
	"b":{"type":"choice","instructions":"Is it dry?","criteria":{"yes":"It is.","no":"It is not."}}}`

func TestDecisions(t *testing.T) {
	e := startDecide(t, "decide")
	for model, want := range map[string]any{"": nil, `"model":"decide",`: nil, `"model":"decide/second",`: "second"} {
		resp := e.post("/v1/decisions", "{"+model+twoQuestions+"}")
		body := readBody(t, resp)
		var got struct {
			Model   string
			Answers map[string]struct{ Choice, Source string }
			Sources []string
			Failed  []string
		}
		if err := json.Unmarshal([]byte(body), &got); err != nil || resp.StatusCode != 200 {
			t.Fatalf("%s: %d %s", model, resp.StatusCode, body)
		}
		if got.Model != "decide" || len(got.Answers) != 2 || got.Answers["a"].Choice != "yes" || got.Answers["b"].Source != "second" ||
			len(got.Sources) != 1 || got.Sources[0] != "second" || len(got.Failed) != 1 {
			t.Errorf("%s: %s", model, body)
		}
		lines := strings.Split(strings.TrimSpace(e.readOut("decide.runs")), "\n")
		var run map[string]any
		json.Unmarshal([]byte(lines[len(lines)-1]), &run)
		if run["model"] != want || run["state"] != "[0] It is raining." || len(run["questions"].(map[string]any)) != 2 {
			t.Errorf("%s: the service got %v", model, run)
		}
	}
	if l := e.srv.Service("decide").Info().Last; l == nil || l.Questions != 2 || len(l.Route) != 1 {
		t.Errorf("last %+v", l)
	}
	if _, body := e.getAt(e.base, "/v1/models"); !strings.Contains(body, `"second"`) {
		t.Errorf("the sources are not in /v1/models: %s", body)
	}
}

func TestDecisionsRefused(t *testing.T) {
	e := startDecide(t, "decide")
	for _, c := range []struct {
		body, why string
		status    int
	}{
		{`{"model":"nope",` + twoQuestions + `}`, "nope", 404},
		{`{"model":"emb",` + twoQuestions + `}`, "answers no decisions", 400},
		{`{"questions":{"a":{"type":"choice","criteria":{"x":"","y":""}}}}`, "state is required", 400},
		{`{"state":"s","questions":{}}`, "no question", 400},
		{`{"state":"s","questions":{"a":{"type":"scale","criteria":{"x":"","y":""}}}}`, "only choice", 400},
		{`{"state":"s","questions":{"a":{"type":"choice","criteria":{"x":""}}}}`, "two choices", 400},
		{`[]`, "state (text)", 400},
	} {
		resp := e.post("/v1/decisions", c.body)
		if body := readBody(t, resp); resp.StatusCode != c.status || !strings.Contains(body, c.why) {
			t.Errorf("%s: %d %s", c.body, resp.StatusCode, body)
		}
	}
	resp := e.post("/v1/responses", `{"model":"decide","input":"x"}`)
	if body := readBody(t, resp); resp.StatusCode != 400 || !strings.Contains(body, "/v1/decisions") {
		t.Errorf("responses on a decide service: %d %s", resp.StatusCode, body)
	}
	if e.readOut("decide.runs") != "" {
		t.Error("a refused request reached the service")
	}
}

func TestDecisionsFail(t *testing.T) {
	e := startDecide(t, "decide_err")
	resp := e.post("/v1/decisions", "{"+twoQuestions+"}")
	if body := readBody(t, resp); resp.StatusCode != 502 || !strings.Contains(body, "4:00 PM") {
		t.Errorf("status %d %s", resp.StatusCode, body)
	}
	if e.srv.Service("decide").Info().State != StateUp {
		t.Error("an error dropped the decide service")
	}
	e = startDecide(t, "decide_short")
	resp = e.post("/v1/decisions", "{"+twoQuestions+"}")
	if body := readBody(t, resp); resp.StatusCode != 502 {
		t.Errorf("status %d %s", resp.StatusCode, body)
	}
	if in := e.waitState("decide", StateFailed, 5*time.Second); !strings.Contains(in.Reason, `rule 5: no answer to question "b"`) {
		t.Errorf("reason %q", in.Reason)
	}
}

func TestDecisionsCancelled(t *testing.T) {
	e := startDecide(t, "decide_hang")
	ctx, leave := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", e.base+"/v1/decisions", strings.NewReader("{"+twoQuestions+"}"))
	req.Header.Set("Content-Type", "application/json")
	answered := make(chan error, 1)
	go func() {
		resp, err := http.DefaultClient.Do(req)
		if err == nil {
			resp.Body.Close()
		}
		answered <- err
	}()
	wait := func(file string) {
		t.Helper()
		for end := time.Now().Add(10 * time.Second); e.readOut(file) == ""; time.Sleep(20 * time.Millisecond) {
			if time.Now().After(end) {
				t.Fatalf("nothing in %s", file)
			}
		}
	}
	wait("decide.runs")
	leave()
	if err := <-answered; err == nil {
		t.Error("a request without an answer ended well")
	}
	wait("cancel")
}
