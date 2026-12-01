"""Print a final summary for the unit test suite."""


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    passed = len(terminalreporter.stats.get("passed", []))
    failed = len(terminalreporter.stats.get("failed", []))
    skipped = len(terminalreporter.stats.get("skipped", []))
    print(
        f"\nUNIT TEST FUNCTION SUMMARY: "
        f"{passed} passed, {failed} failed, {skipped} skipped",
        flush=True,
    )
    if exitstatus == 0 and failed == 0:
        print("ALL UNIT TEST FUNCTIONS FINISHED SUCCESSFULLY", flush=True)
    else:
        print("ONE OR MORE UNIT TEST FUNCTIONS DID NOT PASS", flush=True)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    passed = len(terminalreporter.stats.get("passed", []))
    failed = len(terminalreporter.stats.get("failed", []))
    skipped = len(terminalreporter.stats.get("skipped", []))
    print(
        f"\nUNIT TEST FUNCTION SUMMARY: "
        f"{passed} passed, {failed} failed, {skipped} skipped",
        flush=True,
    )
    if exitstatus == 0 and failed == 0:
        print("ALL UNIT TEST FUNCTIONS FINISHED SUCCESSFULLY", flush=True)
    else:
        print("ONE OR MORE UNIT TEST FUNCTIONS DID NOT PASS", flush=True)
