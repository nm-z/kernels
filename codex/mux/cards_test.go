package mux

import (
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// Lines of the real pci.ids.
const somePCINames = `# a comment
1002  Advanced Micro Devices, Inc. [AMD/ATI]
	6860  Vega 10 [Instinct MI25/MI25x2/V340/V320]
	6864  Vega 10 [Radeon Pro V340/Instinct MI25x2]
		1002 0c00  a subsystem [Tesla M60]
	699f  Lexa PRO [Radeon 540/540X/550/550X / RX 540X/550/550X]
10de  NVIDIA Corporation
	13f2  GM204GL [Tesla M60]
1a03  ASPEED Technology, Inc.
	2000  ASPEED Graphics Family
C 03  Display controller
	00  VGA compatible controller
`

// cardsOn is a machine with these PCI devices, each "class vendor:device".
func cardsOn(t *testing.T, devices ...string) *cards {
	t.Helper()
	dir := t.TempDir()
	names := filepath.Join(dir, "pci.ids")
	bus := filepath.Join(dir, "devices")
	if err := os.WriteFile(names, []byte(somePCINames), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(bus, 0o755); err != nil {
		t.Fatal(err)
	}
	for i, device := range devices {
		var class, vendor, id string
		if _, err := fmt.Sscanf(device, "%6s %4s:%4s", &class, &vendor, &id); err != nil {
			t.Fatal(err)
		}
		at := filepath.Join(bus, fmt.Sprintf("0000:%02x:00.0", i))
		os.Mkdir(at, 0o755)
		for name, value := range map[string]string{"class": class, "vendor": vendor, "device": id} {
			if err := os.WriteFile(filepath.Join(at, name), []byte("0x"+value+"\n"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	return &cards{bus: bus, ids: []string{filepath.Join(dir, "none"), names}}
}

// takeOut removes every card with this id from the machine.
func (c *cards) takeOut(t *testing.T, id string) {
	t.Helper()
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, one := range c.here {
		if one.id == id {
			if err := os.RemoveAll(filepath.Join(c.bus, one.at)); err != nil {
				t.Fatal(err)
			}
		}
	}
	c.at = time.Time{} // look anew
}

func TestCards(t *testing.T) {
	const (
		four   = "4x Radeon Pro V340 (gfx900)"
		v340   = "038000 1002:6864"
		v340b  = "038000 1002:6860"
		lexa   = "030000 1002:699f"
		m60    = "030200 10de:13f2"
		aspeed = "030000 1a03:2000"
		sound  = "040300 1002:6864"
	)
	lexaName := "Radeon 540/540X/550/550X / RX 540X/550/550X"
	host, _ := os.Hostname()
	for _, c := range []struct {
		name string
		here []string
		text string
		want string
	}{
		{"all here", []string{v340, v340, lexa, v340, v340}, four, four},
		{"under two ids", []string{v340, v340, v340b, v340b}, four, four},
		{"taken out", []string{lexa}, four, "missing: " + four + "; here: 1x " + lexaName},
		{"some left", []string{v340, aspeed, v340}, four, "missing: " + four + "; here: 2x Radeon Pro V340/Instinct MI25x2, 1x ASPEED Graphics Family"},
		{"only its sound", []string{sound}, four, "missing: " + four + "; here: no graphics card"},
		{"one, not counted", []string{m60, m60}, "Tesla M60 die 1 (sm_52)", "Tesla M60 die 1 (sm_52)"},
		{"a later name of the row", []string{lexa}, "Radeon RX 550", "Radeon RX 550"},
		{"unknown card here", []string{"030000 10de:ffff"}, "Tesla M60", "missing: Tesla M60; here: 1x PCI 10de:ffff"},
		{"with this machine's name", nil, host + " Tesla M60", "missing: Tesla M60; here: no graphics card"},
		{"a processor", nil, "CPU, 24 threads", "CPU, 24 threads"},
		{"nothing said", []string{m60}, "", ""},
	} {
		if got := cardsOn(t, c.here...).check(c.text); got != c.want {
			t.Errorf("%s: %q, want %q", c.name, got, c.want)
		}
	}
	// without the names or the bus nothing is claimed
	for _, broken := range []func(*cards){func(c *cards) { c.ids = c.ids[:1] }, func(c *cards) { c.bus += "/none" }} {
		c := cardsOn(t, v340)
		broken(c)
		if got := c.check(four); got != four+" (not checked)" {
			t.Errorf("not checked: %q", got)
		}
	}
}

// A running service is listed with the device it reports, one that is down with what the machine has.
func TestDeviceShown(t *testing.T) {
	const v340 = "038000 1002:6864"
	here := cardsOn(t, "030000 1002:699f", v340, v340, v340, v340)
	e := startMuxOpts(t, Options{cards: here},
		epSpec{name: "emb", scenario: "embed", kind: KindEmbed, device: "4x Radeon Pro V340"},
		epSpec{name: "eng", scenario: "basic", device: "Radeon RX 550"})
	device := func(name string) string { return e.srv.Service(name).Info().Device }
	e.waitState("emb", StateUp, 10*time.Second)
	if got := device("emb"); got != "fake embed gpu" {
		t.Errorf("up: %q", got)
	}
	if got := device("eng"); got != "Radeon RX 550" {
		t.Errorf("an engine that reports none: %q", got)
	}
	e.at(e.base, http.MethodPost, "/v1/services/emb/down", "").Body.Close()
	e.waitState("emb", StateDown, 10*time.Second)
	here.takeOut(t, "1002:6864")
	if got, want := device("emb"), "missing: 4x Radeon Pro V340; here: 1x Radeon 540/540X/550/550X / RX 540X/550/550X"; got != want {
		t.Errorf("down: %q, want %q", got, want)
	}
}
