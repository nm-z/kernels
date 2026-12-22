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

	mu    sync.Mutex
	named map[string][]string // a card's name in lower case → the PCI ids that have it; nil until read
	names map[string]string   // PCI id → its name in pci.ids
	at    time.Time           // when the bus was last read
	here  []string            // the PCI ids of the display controllers on it, one per card
	err   error               // why the last look failed
}

// cardsFor is how long one look at the bus holds.
const cardsFor = 10 * time.Second

func newCards() *cards {
	return &cards{bus: "/sys/bus/pci/devices", ids: []string{"/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids"}}
}

var cardCount = regexp.MustCompile(`(?:^|\s)(\d+)\s*x\s`)

// check is what to show for a service that has not reported its device: the text of its service.yaml when its
// cards are here or it names none, else that they are missing and what is here.
func (c *cards) check(text string) string {
	if text == "" {
		return ""
	}
	if host, err := os.Hostname(); err == nil {
		text = strings.TrimPrefix(text, host+" ")
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.look(); c.err != nil {
		return text + " (not checked)"
	}
	wanted := c.namedIn(text)
	if len(wanted) == 0 {
		return text
	}
	need, have := 1, 0
	if m := cardCount.FindStringSubmatch(text); m != nil {
		need, _ = strconv.Atoi(m[1])
	}
	for _, id := range c.here {
		if wanted[id] {
			have++
		}
	}
	if have >= need {
		return text
	}
	return fmt.Sprintf("missing: %s; here: %s", text, c.list())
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
			c.here = append(c.here, value("vendor")+":"+value("device"))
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
	for _, id := range c.here {
		if count[id]++; count[id] == 1 {
			order = append(order, id)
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
