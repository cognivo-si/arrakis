// Command releasebuild writes a local demo release that adds a LexUZ corpus snapshot as related corpus.
package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/release"
)

func main() {
	base := flag.String("base", "../db/releases/demo-draft-r1", "release whose reviewed provisions, rules and channels are kept")
	corpus := flag.String("corpus", "", "provisions.jsonl from a huquqim-ai-data LexUZ core snapshot")
	out := flag.String("out", "../db/releases/local/demo-draft-r2", "new, empty output directory")
	id := flag.String("release-id", "demo-draft-r2", "release ID written to the manifest")
	flag.Parse()
	if *corpus == "" {
		fmt.Fprintln(os.Stderr, "releasebuild: -corpus is required")
		os.Exit(2)
	}
	if err := release.BuildRelated(*base, *corpus, *out, *id, time.Now()); err != nil {
		fmt.Fprintln(os.Stderr, "releasebuild:", err)
		os.Exit(1)
	}
	fmt.Println("wrote", *out)
}
