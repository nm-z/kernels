package main

import (
	"io"
	"os"
	"strings"
	"testing"

	"github.com/nm-z/kernels/codex/mux"
)

func TestHumanCtx(t *testing.T) {
	for n, want := range map[int]string{0: "-", 131072: "128k", 128000: "128k", 400000: "400k", 4096: "4k", 1500: "1500"} {
		if got := humanCtx(n); got != want {
			t.Errorf("humanCtx(%d) = %q, want %q", n, got, want)
		}
	}
}

func TestShownState(t *testing.T) {
	for s, want := range map[string]string{"up": "up", "busy": "busy", "down": "down", "starting": "down", "failed": "down", "done": "down"} {
		if got := shownState(s); got != want {
			t.Errorf("shownState(%q) = %q, want %q", s, got, want)
		}
	}
}

func TestDeviceOn(t *testing.T) {
	if got := deviceOn("archy", "archy 2x Tesla M60 (sm_52)"); got != "2x Tesla M60 (sm_52)" {
		t.Errorf("got %q", got)
	}
	if got := deviceOn("archy", "archyx M60"); got != "archyx M60" {
		t.Errorf("only the whole host name is dropped: got %q", got)
	}
}

func TestRefusalText(t *testing.T) {
	const why = "not started: missing: 4x Radeon Pro V340; here: 1x Radeon 540"
	if got := refusalText("POST /x", []byte(`{"error":{"code":"no_room","message":"`+why+`","param":null}}`+"\n")); got != why {
		t.Errorf("got %q", got)
	}
	if got := refusalText("POST /x", []byte("bad gateway\n")); got != "POST /x: bad gateway" {
		t.Errorf("got %q", got)
	}
}

// What stands under the table: why a service is not started, and that one runs without a lease.
func TestPrintServicesReasons(t *testing.T) {
	out := printed(func() {
		printServices([]hostServices{{Host: "sentry", Data: []mux.ServiceInfo{
			{Name: "a", State: "down", Reason: "not started: 812 MiB of memory are left"},
			{Name: "b", State: "up", NoLease: "dsh: there is no op place"},
			{Name: "c", State: "up", Lease: "sentry-1"}}}})
	})
	if !strings.HasSuffix(out, "\nsentry/a: not started: 812 MiB of memory are left\nsentry/b: no lease, dsh: there is no op place\n") {
		t.Errorf("table:\n%s", out)
	}
}

func printed(f func()) string {
	r, w, _ := os.Pipe()
	stdout := os.Stdout
	os.Stdout = w
	f()
	w.Close()
	os.Stdout = stdout
	b, _ := io.ReadAll(r)
	return string(b)
}

// The table lists services only: no row for a machine without any, no LAST RUN column.
func TestPrintServicesRows(t *testing.T) {
	out := printed(func() {
		printServices([]hostServices{
			{Host: "archy", Data: []mux.ServiceInfo{{Name: "nemotron-3-embed-8b", Kind: "embed", State: "starting", Ctx: 131072, Device: "archy 2x Tesla M60"}}},
			{Host: "benji", Error: "unreachable: no route to host"},
		})
	})
	if strings.Contains(out, "benji") || strings.Contains(out, "unreachable") || strings.Contains(out, "LAST RUN") {
		t.Errorf("table:\n%s", out)
	}
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) != 2 || !strings.Contains(lines[1], "down") || !strings.Contains(lines[1], "128k") ||
		!strings.HasSuffix(lines[1], " 2x Tesla M60") {
		t.Errorf("want the header and one archy row (down, 128k, device without the host):\n%s", out)
	}
}
