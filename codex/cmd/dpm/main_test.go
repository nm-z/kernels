// What the check accepts and refuses, without an engine or a desktop.
package main

import (
	"fmt"
	"strings"
	"testing"
)

// reading is one sample of cards whose level and states are given as "level state/top".
func reading(phase string, cards ...string) sample {
	s := sample{Run: "r1", Phase: phase}
	for i, c := range cards {
		var force string
		var clock, top int
		if n, e := fmt.Sscanf(strings.Replace(c, "/", " ", 1), "%s %d %d", &force, &clock, &top); n != 3 {
			panic(e)
		}
		s.Dies = append(s.Dies, fmt.Sprintf("0000:%02x:00.0", 4+i))
		s.Force, s.Sclk, s.Top = append(s.Force, force), append(s.Sclk, &clock), append(s.Top, &top)
	}
	return s
}

func refusal(dies int, complete bool, samples ...sample) (why string) {
	defer func() {
		if e := recover(); e != nil {
			why = fmt.Sprint(e)
		}
	}()
	state{samples: samples}.validate(dies, complete)
	return ""
}

func TestReadings(t *testing.T) {
	idle, up, high := "auto 0/7", "high 1/7", "high 7/7" // an RX 550: 0.1 s after `high` its clock is at state 1 of 7
	one := func(phase, card string) sample { return reading(phase, card) }
	missing := one("running", high)
	missing.Sclk[0] = nil
	failed := one("running", high)
	failed.Error = "pp_dpm_sclk marks no active state"
	for _, c := range []struct {
		name     string
		dies     int
		complete bool
		samples  []sample
		why      string
	}{
		{"a whole run", 1, true, []sample{one("before", idle), one("launch", up), one("running", high), one("running", high), one("after", idle)}, ""},
		{"a run so far", 1, false, []sample{one("before", idle), one("launch", up)}, ""},
		{"two dies", 2, true, []sample{reading("before", idle, idle), reading("launch", up, high), reading("running", high, high), reading("after", idle, idle)}, ""},
		{"not idle before", 1, false, []sample{one("before", "auto 3/7")}, "before: auto sclk 3 of 7"},
		{"left forced before", 1, false, []sample{one("before", "high 0/7")}, "before: high sclk 0 of 7"},
		{"launched at auto", 1, false, []sample{one("before", idle), one("launch", "auto 0/7")}, "launch: auto sclk 0 of 7"},
		{"forced, but the clock stays down", 1, false, []sample{one("before", idle), one("launch", up), one("running", "high 0/7")}, "running: high sclk 0 of 7"},
		{"falls back during the run", 1, false, []sample{one("before", idle), one("launch", up), one("running", high), one("running", "high 6/7")}, "running: high sclk 6 of 7"},
		{"one die of two stays down", 2, false, []sample{reading("before", idle, idle), reading("launch", up, up), reading("running", high, "high 0/7")}, "0000:05:00.0 running"},
		{"stays up after", 1, true, []sample{one("before", idle), one("launch", up), one("running", high), one("after", "auto 7/7")}, "after: auto sclk 7 of 7"},
		{"left forced after", 1, true, []sample{one("before", idle), one("launch", up), one("running", high), one("after", "high 7/7")}, "after: high sclk 7 of 7"},
		{"a die too few", 2, false, []sample{one("before", idle)}, "incomplete die measurements"},
		{"a card with one state", 1, false, []sample{one("before", "auto 0/0")}, "missing clock levels"},
		{"no clock", 1, false, []sample{one("before", idle), one("launch", up), missing}, "missing clock levels"},
		{"a failed reading", 1, false, []sample{one("before", idle), one("launch", up), failed}, "marks no active state"},
		{"no reading while it runs", 1, true, []sample{one("before", idle), one("launch", up), one("after", idle)}, "missing running state"},
		{"no reading after it", 1, true, []sample{one("before", idle), one("launch", up), one("running", high)}, "or cleanup"},
		{"no readings at all", 1, true, nil, "missing engine DPM measurements"},
	} {
		if got := refusal(c.dies, c.complete, c.samples...); c.why == "" && got != "" || !strings.Contains(got, c.why) {
			t.Errorf("%s: refused with %q, want %q", c.name, got, c.why)
		}
	}
}

func TestProgressOnTheScreen(t *testing.T) {
	prefill, decode := progress{Phase: "prefill"}, progress{Phase: "decode"}
	prefill.Prefill.Done, prefill.Prefill.Total, decode.Decode.Tokens = 1024, 2922, 80
	live := []progress{prefill, decode}
	for text, want := range map[string]bool{
		"o Working (9s + esc to interrupt) - prefill 1,024/2,922 - 202 tok/s": true,
		"* Working (4s + esc to interrupt) - decode 8@ tok - 31.5 tok/s":      true, // (a slashed zero)
		"prefill 1,024/2,923 - 202 tok/s":                                     false,
		"decode 88 tok":                                                       false,
		"1024 2922 80":                                                        false,
	} {
		if matches(text, live) != want {
			t.Errorf("%q: want %v", text, want)
		}
	}
}

func TestOnlyThePromptPasses(t *testing.T) {
	said := func(role, text string) message {
		return message{Role: role, Content: []struct{ Text string }{{text}}}
	}
	first, second := requests[0].prompt, requests[1].prompt
	talk := []message{said("developer", "Answer directly."), said("user", "<environment_context>"), said("user", first)}
	if !asks(talk, first) || asks(talk, second) {
		t.Error("the first request")
	}
	talk = append(talk, said("assistant", "1 2 3"), said("user", second))
	if asks(talk, first) || !asks(talk, second) {
		t.Error("the second request")
	}
	if asks([]message{said("user", "Write a title for: "+first)}, first) || asks(nil, first) {
		t.Error("a request that is not the prompt")
	}
}

func TestLowestEffort(t *testing.T) {
	for want, offered := range map[string][]string{"none": {"high", "none"}, "low": {"xhigh", "medium", "low"}} {
		if got := lowest(offered); got != want {
			t.Errorf("%v: %s, want %s", offered, got, want)
		}
	}
}
