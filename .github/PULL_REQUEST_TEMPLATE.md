## Summary

<!-- What this changes and why. Reference issues, such as Fixes #12. -->

## How it was tested

<!-- Keep the kinds of evidence apart. Delete the lines that do not apply. -->

- Unit tests:
- Fake model servers (say how you checked that no two were alive at once):
- Real GPU (card, model servers, load times, log lines):
- Not tested:

## Checklist

- [ ] `blood check`
- [ ] `blood lint` reports 0 findings
- [ ] `blood test`
- [ ] Every start and stop of a model server still happens under the `gpu` lock
- [ ] README updated if behaviour, config fields or endpoints changed
