package mux

import (
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
)

// seen is the time the supervision loop gets to act on an exit before a test lets the next event happen.
const seen = 200 * time.Millisecond

func waitGone(pid int) {
	for pidAlive(pid) {
		time.Sleep(time.Millisecond)
	}
	time.Sleep(seen)
}

// A job sends `finished` and exits at once. Here its exit is always seen first: mux logs the registration
// before it reads on, and that log line returns only when the process is gone.
func TestLastLineReadAfterExit(t *testing.T) {
	logf := func(format string, args ...any) {
		t.Logf(format, args...)
		if strings.Contains(format, "registered (pid %d") {
			waitGone(args[2].(int))
		}
	}
	// The job counts as silent while its line is held back; how long that may last is not tested here.
	opts := Options{Logf: logf, JobProgressEvery: time.Minute}
	e := startMuxOpts(t, opts, epSpec{name: "j", scenario: "job_quick", kind: KindJob})
	if done := e.waitState("j", StateDone, 10*time.Second); done.Reason != "nothing to do" {
		t.Errorf("reason %q", done.Reason)
	}
}

// lateListener hands a connection over only when the process that opened it is gone and the supervision loop has had
// time to act on that.
type lateListener struct{ net.Listener }

func (l lateListener) Accept() (net.Conn, error) {
	nc, err := l.Listener.Accept()
	if err != nil {
		return nil, err
	}
	if pid, _, err := peerCred(nc.(*net.UnixConn)); err == nil && pid != os.Getpid() {
		waitGone(pid)
	}
	return nc, nil
}

// A job registers, sends `finished` and exits before mux has taken its connection.
func TestLastLineOfAnUnseenConnection(t *testing.T) {
	quick := func(t *testing.T, name string, opts Options) {
		opts.services = func(l net.Listener) net.Listener { return lateListener{l} }
		opts.JobProgressEvery = time.Minute
		e := startMuxOpts(t, opts, epSpec{name: name, scenario: "job_quick", kind: KindJob})
		if done := e.waitState(name, StateDone, 10*time.Second); done.Reason != "nothing to do" {
			t.Errorf("reason %q", done.Reason)
		}
	}
	t.Run("plain", func(t *testing.T) { quick(t, "j", Options{}) })
	t.Run("systemd", func(t *testing.T) {
		quick(t, "q"+strconv.Itoa(os.Getpid()), Options{Supervisor: "systemd", Unit: standInUnit(t)})
	})
}

// exitOnClose is a service's connection. Close returns when the process has exited because of it.
type exitOnClose struct {
	net.Conn
	pid int
}

func (c exitOnClose) Close() error {
	err := c.Conn.Close()
	waitGone(c.pid)
	return err
}

// mux closes the connection of a service that breaks a rule, and the service exits when it sees that. Here
// its exit is always seen before mux goes on. The rule it broke is the reason it failed, and the process
// that comes after it is not stopped for it.
func TestBrokenRuleIsTheReasonAfterExit(t *testing.T) {
	e := startShim(t, "shim_noroute")
	svc := e.srv.Service("s")
	svc.mu.Lock()
	svc.conn.wmu.Lock()
	svc.conn.nc = exitOnClose{svc.conn.nc, svc.p.pid}
	svc.conn.wmu.Unlock()
	svc.mu.Unlock()
	resp := e.post("/v1/responses", shimBody)
	readSSE(t, resp.Body)
	resp.Body.Close()
	if in := e.waitState("s", StateFailed, 5*time.Second); !strings.Contains(in.Reason, "an auto shim must send route") {
		t.Errorf("reason %q", in.Reason)
	}

	e.at(e.base, http.MethodPost, "/v1/services/s/up", "").Body.Close()
	next := e.waitState("s", StateUp, 5*time.Second)
	time.Sleep(seen)
	if in := svc.Info(); in.State != StateUp || in.PID != next.PID {
		t.Errorf("the next process: state %s, reason %q", in.State, in.Reason)
	}
}

// What mux waits for after an exit: first every connection it has taken and not placed yet, then the last line of
// those that are the process's.
func TestReadOutWaitsForUnplacedConnections(t *testing.T) {
	e := startMux(t)
	p := &proc{}
	known := e.srv.hello()
	read := make(chan struct{})
	go func() { p.readOut(e.srv); close(read) }()
	still := func(what string) {
		t.Helper()
		select {
		case <-read:
			t.Fatalf("it did not wait for %s", what)
		case <-time.After(seen):
		}
	}
	still("the connection to be placed")
	c := &svcConn{read: make(chan struct{})}
	p.addConn(c)
	known()
	still("the last line of the connection")
	close(c.read)
	select {
	case <-read:
	case <-time.After(readOutLimit / 2):
		t.Error("it waits on after the last line")
	}
}

func TestProcContainsItsPeers(t *testing.T) {
	for _, c := range []struct {
		what  string
		scope string
		from  peer
		want  bool
	}{
		{"the process, which has exited", "", peer{pid: 10}, true},
		{"the process, which has exited, with a scope", "mux-a.scope", peer{pid: 10}, true},
		{"a descendant", "", peer{pid: 12, parents: []int{11, 10}}, true},
		{"a process in the scope", "mux-a.scope", peer{pid: 12, cgroup: "0::/x.slice/mux-a.scope\n"}, true},
		{"another process", "", peer{pid: 12, parents: []int{11, 9}}, false},
		{"another process, with a scope", "mux-a.scope", peer{pid: 12, cgroup: "0::/x.slice/mux-b.scope\n", parents: []int{10}}, false},
	} {
		if got := (&proc{pid: 10, scope: c.scope}).contains(c.from); got != c.want {
			t.Errorf("%s: %v, want %v", c.what, got, c.want)
		}
	}
}
