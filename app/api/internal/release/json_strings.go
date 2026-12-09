package release

import (
	"errors"
	"strconv"
)

var errUnpairedSurrogate = errors.New("JSON string contains an unpaired surrogate escape")

// checkSurrogateEscapes runs on raw JSON so the decoder cannot replace invalid
// UTF-16 surrogates with U+FFFD before validation.
func checkSurrogateEscapes(raw []byte) error {
	inString := false
	for i := 0; i < len(raw); i++ {
		if raw[i] == '"' {
			inString = !inString
			continue
		}
		if !inString || raw[i] != '\\' {
			continue
		}
		i++
		if i == len(raw) || raw[i] != 'u' {
			continue
		}
		if i+4 >= len(raw) {
			return errors.New("invalid JSON string escape")
		}
		point, err := strconv.ParseUint(string(raw[i+1:i+5]), 16, 16)
		if err != nil {
			return errors.New("invalid JSON string escape")
		}
		i += 4
		if point < 0xd800 || point > 0xdfff {
			continue
		}
		if point >= 0xdc00 || i+6 >= len(raw) || raw[i+1] != '\\' || raw[i+2] != 'u' {
			return errUnpairedSurrogate
		}
		low, err := strconv.ParseUint(string(raw[i+3:i+7]), 16, 16)
		if err != nil || low < 0xdc00 || low > 0xdfff {
			return errUnpairedSurrogate
		}
		i += 6
	}
	return nil
}
