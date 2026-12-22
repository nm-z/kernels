package mux

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
	"unsafe"
)

const fakeSegment = 1 << 20

// memfd is host memory behind a descriptor, what a dma-buf is for a card's memory.
func memfd(name string, size int) (*os.File, []byte, error) {
	nr := map[string]uintptr{"amd64": 319, "arm64": 279}[runtime.GOARCH]
	b, _ := syscall.BytePtrFromString(name)
	d, _, errno := syscall.Syscall(nr, uintptr(unsafe.Pointer(b)), 1 /* close on exec */, 0)
	if errno != 0 {
		return nil, nil, errno
	}
	if err := syscall.Ftruncate(int(d), int64(size)); err != nil {
		return nil, nil, err
	}
	m, err := syscall.Mmap(int(d), 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	return os.NewFile(d, name), m, err
}

func fakeContents(key string) []byte {
	h := sha256.Sum256([]byte(key))
	return bytes.Repeat(h[:], fakeSegment/len(h))
}

// fakeWeights is an engine's load: it asks for the segments out/keys names, maps those mux keeps and makes the
// others. With out/die-after N it kills itself after the N-th it made.
func fakeWeights(out string, note func(name, s string)) {
	fail := func(what string, err error) {
		note("weights", fmt.Sprintf("%s: %v\n", what, err))
		os.Exit(5)
	}
	nc, err := net.Dial("unix", os.Getenv("MUX_SOCK"))
	if err != nil {
		fail("dial", err)
	}
	defer nc.Close()
	uc := nc.(*net.UnixConn)
	type answer struct {
		Op, Message string
		Segments    []SegmentInfo
	}
	ask := func(v map[string]any, f *os.File) (answer, *os.File) {
		if err := sendWithFile(uc, v, f); err != nil {
			fail("send", err)
		}
		buf, oob := make([]byte, 1<<20), make([]byte, syscall.CmsgSpace(4))
		n, oobn, _, _, err := uc.ReadMsgUnix(buf, oob)
		if err != nil {
			fail("read", err)
		}
		var a answer
		if err := json.Unmarshal(buf[:n], &a); err != nil {
			fail("answer", err)
		}
		if a.Op == "error" {
			fail("mux", fmt.Errorf("%s", a.Message))
		}
		var g *os.File
		if fds, _ := descriptors(oob[:oobn]); len(fds) == 1 {
			g = os.NewFile(uintptr(fds[0]), "segment")
		}
		return a, g
	}
	b, _ := os.ReadFile(out + "/keys")
	keys := strings.Fields(string(b))
	left := -1
	if b, err := os.ReadFile(out + "/die-after"); err == nil {
		os.Remove(out + "/die-after")
		left, _ = strconv.Atoi(strings.TrimSpace(string(b)))
	}
	ask(map[string]any{"op": "weights", "service": os.Getenv("MUX_SERVICE")}, nil)
	a, _ := ask(map[string]any{"op": "keep", "keys": keys}, nil)
	held := map[string]SegmentInfo{}
	for _, g := range a.Segments {
		held[g.Key] = g
	}
	for _, k := range keys {
		want := fakeContents(k)
		h := sha256.Sum256(want)
		sum := hex.EncodeToString(h[:])
		if g, ok := held[k]; ok {
			_, f := ask(map[string]any{"op": "segment", "key": k}, nil)
			m, err := syscall.Mmap(int(f.Fd()), 0, int(g.Bytes), syscall.PROT_READ, syscall.MAP_SHARED)
			if err != nil {
				fail("map", err)
			}
			note("weights", fmt.Sprintf("mapped %s %v\n", k, bytes.Equal(m, want) && g.Sum == sum && g.On == "host"))
			continue
		}
		f, m, err := memfd("weights", fakeSegment)
		if err != nil {
			fail("memfd", err)
		}
		copy(m, want)
		ask(map[string]any{"op": "put", "key": k, "on": "host", "sum": sum}, f)
		note("weights", "made "+k+"\n")
		if left--; left == 0 {
			syscallKill(os.Getpid())
		}
	}
	if os.Getenv("MUX_FAKE_PIPE") != "" { // not memory: refused
		r, _, _ := os.Pipe()
		ask(map[string]any{"op": "put", "key": "pipe"}, r)
	}
	note("weights", "loaded\n")
}

// keptHere counts the descriptors of weights this process (mux, in these tests) has open.
func keptHere() int {
	n := 0
	ds, _ := filepath.Glob("/proc/self/fd/*")
	for _, d := range ds {
		if l, err := os.Readlink(d); err == nil && strings.HasPrefix(l, "/memfd:weights") {
			n++
		}
	}
	return n
}

func TestWeightsOutliveTheProcess(t *testing.T) {
	dir := t.TempDir()
	set := func(name, s string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	set("keys", "a b c d")
	set("die-after", "2")
	e := startMux(t, epSpec{name: "w", scenario: "weights", restart: "on-failure", extraEnv: map[string]string{"MUX_FAKE_OUT": dir}})
	log := ""
	// step waits for the next load to end and compares what it did
	step := func(what, want string) {
		t.Helper()
		waitFor(t, 20*time.Second, what, func() bool {
			b, _ := os.ReadFile(filepath.Join(dir, "weights"))
			return strings.HasSuffix(string(b), "loaded\n") && len(b) > len(log)
		})
		b, _ := os.ReadFile(filepath.Join(dir, "weights"))
		got := strings.Join(strings.Split(strings.TrimSpace(strings.TrimPrefix(string(b), log)), "\n"), ", ")
		log = string(b)
		if got != want {
			t.Fatalf("%s:\n got %s\nwant %s", what, got, want)
		}
		e.waitState("w", StateUp, 10*time.Second)
	}
	kept := func(n int) {
		t.Helper()
		in := e.srv.Service("w").Info().Weights
		if n == 0 && in == nil && keptHere() == 0 {
			return
		}
		if in == nil || in.Segments != n || in.Bytes != int64(n)*fakeSegment || keptHere() != n {
			t.Fatalf("mux keeps %+v with %d descriptors, want %d segments", in, keptHere(), n)
		}
	}
	action := func(a string, status int) {
		t.Helper()
		if r := e.post("/v1/services/w/"+a, ""); r.StatusCode != status {
			t.Fatalf("%s: %d %s, want %d", a, r.StatusCode, readBody(t, r), status)
		} else {
			r.Body.Close()
		}
	}

	step("a load that died after two segments, and the next", "made a, made b, mapped a true, mapped b true, made c, made d, loaded")
	kept(4)
	pid := e.srv.Service("w").Info().PID
	syscallKill(pid)
	step("a crash", "mapped a true, mapped b true, mapped c true, mapped d true, loaded")
	kept(4)
	pid = e.srv.Service("w").Info().PID
	action("restart", http.StatusOK)
	step("a restart", "mapped a true, mapped b true, mapped c true, mapped d true, loaded")
	if now := e.srv.Service("w").Info().PID; now == pid {
		t.Fatal("the restart kept the process")
	}
	set("keys", "a c2 d")
	action("restart", http.StatusOK)
	step("a changed layout", "mapped a true, made c2, mapped d true, loaded")
	kept(3)
	action("down", http.StatusOK)
	e.waitState("w", StateDown, 10*time.Second)
	kept(0)
	action("restart", http.StatusConflict)
	action("up", http.StatusOK)
	step("up after down", "made a, made c2, made d, loaded")
	kept(3)
	e.srv.Shutdown()
	if n := keptHere(); n != 0 {
		t.Fatalf("mux ended and keeps %d descriptors", n)
	}
}

func TestWeightsRefusals(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "keys"), []byte("a"), 0o644)
	e := startMux(t, epSpec{name: "w", scenario: "weights", extraEnv: map[string]string{"MUX_FAKE_OUT": dir, "MUX_FAKE_PIPE": "1"}})
	e.waitState("w", StateFailed, 10*time.Second)
	if b, _ := os.ReadFile(filepath.Join(dir, "weights")); !strings.Contains(string(b), "made a\n") || !strings.Contains(string(b), "not a piece of memory") {
		t.Fatalf("a pipe as a segment: %q", b)
	}
	// this process is not one that mux started
	c, err := net.Dial("unix", e.dir+"/s.sock")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	c.Write([]byte(`{"op":"weights","service":"w"}` + "\n"))
	c.SetReadDeadline(time.Now().Add(5 * time.Second))
	if b, _ := io.ReadAll(c); !strings.Contains(string(b), "refused") || strings.Contains(string(b), "segments") {
		t.Fatalf("a stranger asked for the weights: %q", b)
	}
}

// Weights that mux keeps are memory in use to dsh. Here dsh gives out one die of 8 MiB by its own rule: enough memory
// free, and nine tenths of it for `alone` unless free_share says otherwise. The service needs 6 MiB, and 4 of them are
// its weights.
func TestKeptWeightsDoNotKeepTheServiceOut(t *testing.T) {
	const die = 8
	d := startDsh(t, "one")
	var mu sync.Mutex
	old, elsewhere := false, false // a dsh that does not know free_share; one that has only another die
	set := func(o, other bool) { mu.Lock(); old, elsewhere = o, other; mu.Unlock() }
	d.mu.Lock()
	d.answer = func(place map[string]any) map[string]any {
		gpu := place["needs"].(object)["gpu"].(object)
		asked, _ := gpu["memory_mib"].(float64)
		mu.Lock()
		defer mu.Unlock()
		if elsewhere && keptHere() > 0 {
			return object{"ok": true, "target": "one", "here": true, "lease": "one-other", "gpus": []string{"another"}}
		}
		share, said := gpu["free_share"].(float64)
		if !said || old {
			share = 0.9
		}
		if free := float64(die - keptHere()); free < asked || free < share*die {
			return object{"ok": false, "error": "no_room", "text": fmt.Sprintf("%v of %d MiB are free", free, die)}
		}
		return object{"ok": true, "target": "one", "here": true, "lease": "one-00000001", "gpus": []string{"host"}}
	}
	d.mu.Unlock()
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "keys"), []byte("a b c d"), 0o644)
	e := startMuxOpts(t, Options{dsh: d.client()}, epSpec{name: "w", scenario: "weights", restart: "on-failure",
		needs:    &Needs{GPU: &GPUNeeds{Dies: 1, MemoryMiB: 6, Alone: true}},
		extraEnv: map[string]string{"MUX_FAKE_OUT": dir}})
	loads := 0
	step := func(what, want string) {
		t.Helper()
		loads++
		waitFor(t, 20*time.Second, what, func() bool {
			b, _ := os.ReadFile(filepath.Join(dir, "weights"))
			return strings.Count(string(b), "loaded\n") == loads
		})
		b, _ := os.ReadFile(filepath.Join(dir, "weights"))
		if got := strings.Split(string(b), "loaded\n")[loads-1]; strings.Count(got, want) != 4 {
			t.Fatalf("%s: want 4 segments %s, have %q", what, want, got)
		}
		e.waitState("w", StateUp, 10*time.Second)
	}
	crash := func() { syscallKill(e.srv.Service("w").Info().PID) }
	step("the first load", "made")
	crash()
	step("after a crash", "mapped")
	asks := d.heard("place")
	if gpu := asks[len(asks)-1]["needs"].(object)["gpu"].(object); gpu["memory_mib"] != 2.0 || gpu["free_share"] != 0.0 || gpu["alone"] != true {
		t.Errorf("asked for %v, want the 2 MiB that are missing, alone, on a die that need not be empty", gpu)
	}
	e.post("/v1/services/w/restart", "").Body.Close()
	step("after a restart", "mapped")
	set(true, false)
	crash()
	step("under a dsh that wants the die empty", "made") // refused twice, then without the weights
	set(false, true)
	crash()
	step("on another die", "made")
	if ends := d.heard("end"); len(ends) == 0 || ends[len(ends)-1]["lease"] != "one-other" {
		t.Errorf("the place it did not take was not given back: %v", ends)
	}
}
