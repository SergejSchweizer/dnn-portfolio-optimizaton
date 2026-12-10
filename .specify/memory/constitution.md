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

**Version**: 1.1.0 | **Ratified**: TODO(RATIFICATION_DATE): Confirm original adoption date. | **Last Amended**: 2026-12-10
