package mail

import (
	"bufio"
	"context"
	"io"
	"mime"
	"mime/quotedprintable"
	"net"
	"net/mail"
	"strings"
	"testing"
	"time"
)

// fakeServer speaks just enough SMTP for one message, without STARTTLS, and returns what it received.
func fakeServer(t *testing.T) (string, <-chan string) {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = listener.Close() })
	received := make(chan string, 1)
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		reader := bufio.NewReader(conn)
		reply := func(line string) { _, _ = io.WriteString(conn, line+"\r\n") }
		reply("220 fake ESMTP")
		var transcript strings.Builder
		for {
			line, err := reader.ReadString('\n')
			if err != nil {
				return
			}
			command := strings.ToUpper(strings.TrimSpace(line))
			transcript.WriteString(line)
			switch {
			case strings.HasPrefix(command, "EHLO"):
				reply("250-fake")
				reply("250 8BITMIME")
			case command == "DATA":
				reply("354 go ahead")
				for {
					data, err := reader.ReadString('\n')
					if err != nil || data == ".\r\n" {
						break
					}
					transcript.WriteString(data)
				}
				transcript.WriteString("\x00")
				reply("250 queued")
			case command == "QUIT":
				reply("221 bye")
				received <- transcript.String()
				return
			default:
				reply("250 ok")
			}
		}
	}()
	return listener.Addr().String(), received
}

func TestSendThroughLoopbackServer(t *testing.T) {
	addr, received := fakeServer(t)
	from, _ := mail.ParseAddress("Huquqim AI <no-reply@example.invalid>")
	sender := SMTP{Addr: addr, From: from, Now: func() time.Time { return time.Date(2026, 12, 3, 9, 0, 0, 0, time.UTC) }}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	body := "Ваш код подтверждения: 042917\n\nКод действует 10 минут.\n"
	if err := sender.Send(ctx, "person@example.invalid", "Huquqim AI: код подтверждения", body); err != nil {
		t.Fatal(err)
	}
	got := <-received
	if !strings.Contains(got, "MAIL FROM:<no-reply@example.invalid>") || !strings.Contains(got, "RCPT TO:<person@example.invalid>") {
		t.Fatalf("envelope missing:\n%s", got)
	}
	message, _, _ := strings.Cut(got[strings.Index(got, "From: "):], "\x00")
	head, encoded, _ := strings.Cut(message, "\r\n\r\n")
	subject := ""
	for line := range strings.SplitSeq(head, "\r\n") {
		if value, ok := strings.CutPrefix(line, "Subject: "); ok {
			subject, _ = new(mime.WordDecoder).DecodeHeader(value)
		}
	}
	if subject != "Huquqim AI: код подтверждения" || !strings.Contains(head, "Content-Type: text/plain; charset=utf-8") {
		t.Fatalf("headers = %q", head)
	}
	decoded, err := io.ReadAll(quotedprintable.NewReader(strings.NewReader(encoded)))
	if err != nil || strings.ReplaceAll(string(decoded), "\r\n", "\n") != body {
		t.Fatalf("body = %q, %v", decoded, err)
	}
}

func TestCheck(t *testing.T) {
	addr, received := fakeServer(t)
	from, _ := mail.ParseAddress("no-reply@example.invalid")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := (SMTP{Addr: addr, From: from}).Check(ctx); err != nil {
		t.Fatal(err)
	}
	if got := <-received; strings.Contains(got, "MAIL FROM") || strings.Contains(got, "RCPT") {
		t.Fatalf("the check must not start a message:\n%s", got)
	}
	// Nothing listens on a port that was just closed.
	listener, _ := net.Listen("tcp", "127.0.0.1:0")
	closed := listener.Addr().String()
	_ = listener.Close()
	if err := (SMTP{Addr: closed, From: from}).Check(ctx); err == nil {
		t.Fatal("an unreachable server must fail the check")
	}
}

func TestSendRefusesUnsafeInput(t *testing.T) {
	from, _ := mail.ParseAddress("no-reply@example.invalid")
	sender := SMTP{Addr: "127.0.0.1:1", From: from}
	if err := sender.Send(context.Background(), "person@example.invalid\r\nBcc: other@example.invalid", "s", "b"); err == nil {
		t.Fatal("a recipient with a line break must be refused before connecting")
	}
	for host, want := range map[string]bool{"localhost": true, "127.0.0.1": true, "::1": true, "smtp.example.invalid": false, "10.0.0.1": false} {
		if loopback(host) != want {
			t.Fatalf("loopback(%q) != %v", host, want)
		}
	}
}
