package vrrun

import (
	"encoding/json"
	"os"
	"path/filepath"
)

func saveAudit(path string, r any) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".audit-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	err = enc.Encode(r)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	return os.Link(f.Name(), path) // atomic and never overwrites an earlier report
}
