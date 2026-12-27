"""Thin re-export shim delegating pre-submission checks to `psychai.publishing.presubmission`."""

from psychai.publishing.presubmission import (
    PresubmissionAuditor,
    autofill_sub_metadata,
    find_reviewers_via_paperpush,
    is_paperpush_available,
    list_supported_venues,
    run_presubmission_audit,
    write_sub_file,
)

__all__ = [
    "PresubmissionAuditor",
    "is_paperpush_available",
    "list_supported_venues",
    "autofill_sub_metadata",
    "write_sub_file",
    "run_presubmission_audit",
    "find_reviewers_via_paperpush",
]
