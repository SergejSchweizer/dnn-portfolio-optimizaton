# DNN Portfolio Optimization Constitution

## Core Principles

### I. Explicit Requirements

Each feature MUST have observable acceptance criteria before implementation. Requirements,
assumptions, scope boundaries, and material uncertainties MUST be recorded in the relevant
specification or plan. Unresolved decisions that affect results MUST be identified.

### II. Reliable and Reproducible Results

Changes to data processing, models, optimization, or evaluation MUST document their inputs,
assumptions, and relevant configuration. Where randomness affects results, runs MUST provide a
way to record or control random seeds. Evaluation MUST distinguish data used for fitting from data
used for assessment to prevent leakage.

### III. Evidence-Based Verification

Changes MUST be verified with the smallest sufficient existing tests, lint, or build checks.
Behavioral changes MUST include appropriate regression coverage for meaningful edge and error
cases. Reports MUST distinguish checks actually run from checks not run.

### IV. Data and Secret Protection

Credentials and sensitive data MUST NOT be committed or exposed in logs or outputs. Data access
and processing MUST be limited to what the task requires. External data sources and any material
usage constraints MUST be documented when introduced.

### V. Simplicity and Maintainability

Implementations MUST address the stated requirements without unnecessary abstractions or
unrelated changes. New dependencies and architectural complexity MUST have a documented purpose.
Existing project conventions and unrelated user changes MUST be preserved.

### VI. Efficient Compute Device Selection and CPU Utilization

Before starting a computation, the expected CPU and GPU execution times MUST be compared for the
specific workload using a representative benchmark or documented relevant evidence. The comparison
MUST account for available hardware, implementation support, data transfer and setup overhead,
resource limits, correctness, and reproducibility. The computation MUST run on the faster suitable
available device. If a device is unavailable or cannot run the workload correctly, that limitation
and the device choice MUST be documented; a benchmark on an unavailable device is not required.
The comparison method, outcome, and selected device MUST be recorded in the relevant plan,
configuration, or execution documentation.

Computational workloads that can benefit from parallel execution MUST use as many available CPU
cores as practicable. Implementations MUST respect CPU affinity and resource limits, avoid nested
parallelism that oversubscribes cores, and preserve correctness and reproducibility. When using
fewer cores is necessary or more efficient, the reason MUST be documented in the relevant plan,
configuration, or execution documentation.

### VII. Group Work Project Submission Standards

For Group Work Project (GWP) submissions, the report MUST address every question in the
assignment published in the Course Overview without copying the assignment questions into the
report. Each submission MUST follow its assignment's “Submission requirements and format”,
including the specified report length.

Every submission MUST include appropriate in-text citations and corresponding references. The
course instructions state that missing both incurs a grade of zero and partial completion may incur
penalties. Authors MUST use the [In-Text Citations and References Guide](https://drive.google.com/file/d/1QJBsqKxvhrtsmHHOk8KX_N77MXzrD9kb/view?usp=drive_link)
and MUST use the [LIRN Library](https://proxy.lirn.net/WorldQuantUniv?_rwpLaunch=true&groupID=2)
for research; it is accessible from the WQU learning platform's left navigation pane. If access
is unavailable, this limitation MUST be recorded rather than claiming that LIRN was consulted.

Reports MUST use a consistent font type, font size, and formatting throughout; Calibri 11,
Arial 10, or Times 11 are acceptable examples. Charts, graphs, and tables MUST NOT be split across
pages. Graphs MUST include axis labels and scales and an explanation of how to read the data.

The following resources are available for writing and attribution: [Anti-Plagiarism Guide](https://drive.google.com/file/d/1PZ7WLUwtFFmRoIzESv4i6KkOqZaW21zD/view?usp=drive_link),
[Academic Writing Guide](https://drive.google.com/file/d/1Jyh9rYKi2MV626d9fpfe9wYREXDQakld/view?usp=drive_link),
and [Online Writing Resources](https://drive.google.com/file/d/1k_EHz4sbsjLD55Ba0MICsDHP2DMPDAI1/view?usp=drive_link).

## Project Constraints

The project concerns DNN portfolio optimization. Model outputs and evaluation results MUST state
material assumptions and limitations; historical evaluation MUST NOT be presented as a guarantee
of future performance. Technology and data choices MUST be documented when adopted rather than
assumed from the project name.

## Development Workflow

For non-trivial implementation, establish a plan and acceptance criteria, delegate bounded
implementation and independent review as directed by the applicable development instructions,
and inspect the final diff. Address validated review findings and run appropriate checks before
reporting completion. Trivial, clearly scoped, low-risk changes may be handled directly. If a
required review or check cannot be completed, report the limitation.

Each Spec Kit (`speckit-*`) action MUST be performed on its own Git branch, created before the
action changes project files. Preserve existing uncommitted changes when creating or switching
branches. After a successful implementation, the required reviews and checks, including the
project's applicable test coverage requirements, MUST pass before creating a pull request. The
pull request MUST have auto-complete (automatic merge after required checks and approvals) enabled
when the hosting service and repository settings support it. Required branch protections, reviews,
and checks MUST remain in effect. If a branch, pull request, coverage check, or auto-complete
cannot be created or verified, report the limitation and do not claim that step is complete.

## Governance

This constitution governs project planning, implementation, and review, subject to higher-priority
instructions and explicit user direction. Amendments MUST document their rationale and impact,
receive project-owner approval, and identify any required migration. Reviewers MUST assess relevant
changes against these principles and record justified exceptions.

Constitution versions use semantic versioning: MAJOR for incompatible principle removals or
redefinitions, MINOR for new principles or materially expanded guidance, and PATCH for
clarifications or other non-semantic changes. The ratification date records original adoption;
the last-amended date changes when the constitution is amended.

**Version**: 1.4.0 | **Ratified**: TODO(RATIFICATION_DATE): Confirm original adoption date. | **Last Amended**: 2026-12-11
