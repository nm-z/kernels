package mux

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
)

// cards answers whether the graphics cards that a `device:` text names are in this machine: the kernel lists
// what is on the PCI bus, and pci.ids holds the names.
type cards struct {
	bus string   // the kernel's list of PCI devices
	ids []string // where pci.ids may be
	kfd string   // the kernel's list of what AMD's runtime can reckon on
	nv  string   // the list of Nvidia's driver

	mu    sync.Mutex
	named map[string][]string // a card's name in lower case → the PCI ids that have it; nil until read
	names map[string]string   // PCI id → its name in pci.ids
	at    time.Time           // when the bus was last read
	here  []card              // the display controllers on it, one for each die
	err   error               // why the last look failed
}

type card struct{ id, at string } // its PCI id and its address

// cardsFor is how long one look at the bus holds.
const cardsFor = 10 * time.Second

func newCards() *cards {
	return &cards{bus: "/sys/bus/pci/devices", ids: []string{"/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids"},
		kfd: "/sys/class/kfd/kfd/topology/nodes", nv: "/proc/driver/nvidia/gpus"}
}

var cardCount = regexp.MustCompile(`(?:^|\s)(\d+)\s*x\s`)

// check is what to show for a service that has not reported its device: the text of its service.yaml when its
// cards are here or it names none, else that they are missing and what is here.
func (c *cards) check(text string) string { return c.find(text, 1).shown }

// foundCards is what a `device:` text names and what of it is here.
type foundCards struct {
	need    int
	have    []card
	missing bool
	shown   string
}

// find looks for the cards that text names, at least dies of them.
func (c *cards) find(text string, dies int) foundCards {
	if text == "" {
		return foundCards{}
	}
	if host, err := os.Hostname(); err == nil {
		text = strings.TrimPrefix(text, host+" ")
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.look(); c.err != nil {
		return foundCards{shown: text + " (not checked)"}
	}
	wanted := c.namedIn(text)
	if len(wanted) == 0 {
		return foundCards{shown: text}
	}
	f := foundCards{need: 1, shown: text}
	if m := cardCount.FindStringSubmatch(text); m != nil {
		f.need, _ = strconv.Atoi(m[1])
	}
	f.need = maxInt(f.need, dies)
	for _, here := range c.here {
		if wanted[here.id] {
			f.have = append(f.have, here)
		}
	}
	if len(f.have) < f.need {
		f.missing, f.shown = true, fmt.Sprintf("missing: %s; here: %s", text, c.list())
	}
	return f
}

// lacks is why the cards of this machine cannot take a service: those that text names are not all here, or too few of
// them have the memory free. "" when they can, or when nobody can tell. A card counts as free when its driver does not
// tell the kernel's file system what is free on it, as Nvidia's does not.
func (c *cards) lacks(text string, needs *GPUNeeds) string {
	if needs == nil {
		needs = &GPUNeeds{Dies: 1}
	}
	f := c.find(text, needs.Dies)
	if f.missing {
		return f.shown
	}
	free, said := 0, []string(nil)
	for _, here := range f.have {
		whole, used, ok := c.memory(here)
		if !ok || whole-used >= needs.MemoryMiB {
			free++
		}
		if ok {
			said = append(said, fmt.Sprintf("%s has %d of %d MiB", here.at, whole-used, whole))
		}
	}
	if free >= f.need {
		return ""
	}
	return fmt.Sprintf("%d of %d dies have %d MiB of graphics memory free: %s", free, f.need, needs.MemoryMiB, strings.Join(said, ", "))
}

// memory is the graphics memory of a card and what of it is used, in MiB, read new.
func (c *cards) memory(of card) (whole, used int, ok bool) {
	read := func(name string) (int, error) {
		b, err := os.ReadFile(filepath.Join(c.bus, of.at, name))
		if err != nil {
			return 0, err
		}
		n, err := strconv.Atoi(strings.TrimSpace(string(b)))
		return n >> 20, err
	}
	whole, err := read("mem_info_vram_total")
	if err != nil {
		return 0, 0, false
	}
	used, err = read("mem_info_vram_used")
	return whole, used, err == nil
}

// look reads the names once and the bus when the last look is too old.
func (c *cards) look() {
	if c.named == nil {
		if c.err = c.readNames(); c.err != nil {
			return
		}
	}
	if c.err == nil && !c.at.IsZero() && time.Since(c.at) < cardsFor {
		return
	}
	c.at, c.here = time.Now(), nil
	var devices []os.DirEntry
	if devices, c.err = os.ReadDir(c.bus); c.err != nil {
		return
	}
	for _, d := range devices {
		value := func(name string) string {
			b, _ := os.ReadFile(filepath.Join(c.bus, d.Name(), name))
			return strings.TrimPrefix(strings.TrimSpace(string(b)), "0x")
		}
		if strings.HasPrefix(value("class"), "03") { // display controllers
			c.here = append(c.here, card{id: value("vendor") + ":" + value("device"), at: d.Name()})
		}
	}
}

// list is every card here, equal ones counted.
func (c *cards) list() string {
	if len(c.here) == 0 {
		return "no graphics card"
	}
	count := map[string]int{}
	var order []string
	for _, here := range c.here {
		if count[here.id]++; count[here.id] == 1 {
			order = append(order, here.id)
		}
	}
	for i, id := range order {
		name := c.names[id]
		if name == "" {
			name = "PCI " + id
		}
		order[i] = fmt.Sprintf("%dx %s", count[id], name)
	}
	return strings.Join(order, ", ")
}

// namedIn is the PCI ids of every card that text names.
func (c *cards) namedIn(text string) map[string]bool {
	words := strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return unicode.IsSpace(r) || strings.ContainsRune("(),;", r)
	})
	found := map[string]bool{}
	for i := range words {
		for j := i + 1; j <= len(words); j++ {
			for _, id := range c.named[strings.Join(words[i:j], " ")] {
				found[id] = true
			}
		}
	}
	return found
}

// The makers of the cards a service can run on. Only their names are looked for in a text.
var cardMakers = map[string]bool{"1002": true, "10de": true, "8086": true}

func (c *cards) readNames() error {
	var b []byte
	var err error
	for _, path := range c.ids {
		if b, err = os.ReadFile(path); err == nil {
			break
		}
	}
	if err != nil {
		return err
	}
	c.named, c.names = map[string][]string{}, map[string]string{}
	vendor := ""
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "C ") { // the classes come last
			break
		}
		id, name, ok := strings.Cut(strings.TrimPrefix(line, "\t"), "  ")
		if !ok || len(id) != 4 || strings.HasPrefix(line, "#") {
			continue // a comment, an empty line or a subsystem
		}
		if !strings.HasPrefix(line, "\t") {
			vendor = id
			continue
		}
		id = vendor + ":" + id
		chip, sold := name, ""
		if open := strings.Index(name, "["); open >= 0 {
			chip, sold, _ = strings.Cut(name, "[")
			sold, _, _ = strings.Cut(sold, "]")
		}
		c.names[id] = strings.TrimSpace(chip)
		if sold != "" {
			c.names[id] = sold
		}
		if cardMakers[vendor] {
			for _, n := range append(soldAs(sold), strings.TrimSpace(chip)) {
				if n = strings.ToLower(n); tellsACard(n) {
					c.named[n] = append(c.named[n], id)
				}
			}
		}
	}
	return nil
}

// soldAs takes apart what pci.ids writes in brackets: "Radeon 540/550X / RX 550" is a Radeon 540, a Radeon 550X
// and an RX 550.
func soldAs(sold string) []string {
	var out []string
	series := ""
	for _, n := range strings.Split(sold, "/") {
		n = strings.TrimSpace(n)
		if n == "" {
			continue
		}
		if unicode.IsDigit(rune(n[0])) {
			n = strings.TrimSpace(series + " " + n)
		}
		out = append(out, n)
		series = strings.TrimSpace(n[:strings.LastIndex(" "+n, " ")])
	}
	return out
}

// tellsACard keeps names that cannot be ordinary words or numbers: they have letters and digits.
func tellsACard(name string) bool {
	return len(name) >= 4 && strings.ContainsAny(name, "0123456789") && strings.ContainsFunc(name, unicode.IsLetter)
}
