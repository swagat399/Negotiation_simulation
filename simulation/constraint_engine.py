"""
Constraint Engine — powered by Z3 Solver

Validates proposals against scenario-specific constraints.
Only activates when the scenario has mathematical rules to enforce.

Examples of what Z3 handles:
  - Equity split: all shares must sum to 100%
  - Budget negotiation: total spending cannot exceed $10M
  - Trade deal: tariff cannot exceed 25%
  - Territory: allocated land cannot exceed disputed area

Examples where Z3 is NOT needed (skipped automatically):
  - Salary negotiation (2 parties, single number)
  - Yes/no decisions (binary, not math)
  - Qualitative issues (vesting schedule type, role titles)

Usage:
    engine = ConstraintEngine()
    engine.add_rule(SumEquals(issue="equity", parties=["alice","bob","carol"], target=100))
    result = engine.validate({"alice": 45, "bob": 35, "carol": 25})
    # result.is_valid = True
"""

from z3 import Real, Solver, Optimize, sat, Sum
from dataclasses import dataclass, field
from enum import Enum
from config.schemas import Issue, Party


class RuleType(str, Enum):
    SUM_EQUALS = "sum_equals"      # values must sum to exactly X
    SUM_MAX = "sum_max"            # values must sum to at most X
    SUM_MIN = "sum_min"            # values must sum to at least X
    MIN_VALUE = "min_value"        # each value must be >= X
    MAX_VALUE = "max_value"        # each value must be <= X
    RANGE = "range"                # each value must be between X and Y


@dataclass
class ConstraintRule:
    """A single math rule for the negotiation."""
    rule_type: RuleType
    description: str
    issue_id: str                        # which issue this applies to
    party_ids: list[str] = field(default_factory=list)  # which parties (empty = all)
    value: float | None = None           # for sum_equals, sum_max, sum_min, min_value, max_value
    value_min: float | None = None       # for range
    value_max: float | None = None       # for range


@dataclass
class ValidationResult:
    """Result of constraint validation."""
    is_valid: bool
    violations: list[str] = field(default_factory=list)
    suggestion: dict[str, float] | None = None


class ConstraintEngine:
    """
    Universal constraint validator using Z3.
    
    Only activates when rules are added. No rules = no validation = no overhead.
    """

    def __init__(self):
        self.rules: list[ConstraintRule] = []

    @property
    def has_rules(self) -> bool:
        """Check if any constraints exist. If not, skip validation entirely."""
        return len(self.rules) > 0

    def add_rule(self, rule: ConstraintRule):
        """Add a constraint rule."""
        self.rules.append(rule)

    def auto_detect_rules(self, issues: list[Issue], parties: list[Party]):
        """
        Automatically detect constraints from the scenario structure.
        Called after Stage 1 extraction.
        
        Currently detects:
        - Divisible issues where party shares should sum to a total
          (equity, budget allocation, resource sharing)
        """
        party_ids = [p.id for p in parties]

        for issue in issues:
            if not issue.divisible:
                continue

            # Check if this looks like a "shares must sum to total" issue
            # Heuristic: range is 0-100 (percentage) or has a clear total
            if issue.range_low is not None and issue.range_high is not None:
                # Percentage-based issues (equity, market share, allocation)
                if issue.range_low == 0 and issue.range_high == 100:
                    self.add_rule(ConstraintRule(
                        rule_type=RuleType.SUM_EQUALS,
                        description=f"All parties' {issue.description} must sum to 100%",
                        issue_id=issue.id,
                        party_ids=party_ids,
                        value=100.0,
                    ))

                # Per-party minimum (can't go below range_low)
                self.add_rule(ConstraintRule(
                    rule_type=RuleType.MIN_VALUE,
                    description=f"Each party's {issue.description} cannot be below {issue.range_low}",
                    issue_id=issue.id,
                    party_ids=party_ids,
                    value=issue.range_low,
                ))

                # Per-party maximum (can't exceed range_high)
                self.add_rule(ConstraintRule(
                    rule_type=RuleType.MAX_VALUE,
                    description=f"Each party's {issue.description} cannot exceed {issue.range_high}",
                    issue_id=issue.id,
                    party_ids=party_ids,
                    value=issue.range_high,
                ))

    def validate(
        self,
        issue_id: str,
        proposals: dict[str, float],
    ) -> ValidationResult:
        """
        Validate proposals for a single issue against all relevant constraints.

        Args:
            issue_id: Which issue is being checked
            proposals: {party_id: proposed_value}
                Example: {"party_alice": 45, "party_bob": 35, "party_carol": 20}

        Returns:
            ValidationResult with is_valid, violations, and nearest valid suggestion
        """
        # Get rules for this issue
        relevant_rules = [r for r in self.rules if r.issue_id == issue_id]

        if not relevant_rules:
            return ValidationResult(is_valid=True)

        solver = Solver()
        violations = []

        # Create Z3 variables for each party
        z3_vars = {}
        for party_id, value in proposals.items():
            z3_vars[party_id] = Real(party_id)
            solver.add(z3_vars[party_id] == value)

        # Apply each rule
        for rule in relevant_rules:
            # Get the parties this rule applies to
            target_parties = rule.party_ids if rule.party_ids else list(proposals.keys())
            target_vars = [z3_vars[pid] for pid in target_parties if pid in z3_vars]

            if not target_vars:
                continue

            if rule.rule_type == RuleType.SUM_EQUALS:
                solver.add(Sum(target_vars) == rule.value)

            elif rule.rule_type == RuleType.SUM_MAX:
                solver.add(Sum(target_vars) <= rule.value)

            elif rule.rule_type == RuleType.SUM_MIN:
                solver.add(Sum(target_vars) >= rule.value)

            elif rule.rule_type == RuleType.MIN_VALUE:
                for var in target_vars:
                    solver.add(var >= rule.value)

            elif rule.rule_type == RuleType.MAX_VALUE:
                for var in target_vars:
                    solver.add(var <= rule.value)

            elif rule.rule_type == RuleType.RANGE:
                for var in target_vars:
                    if rule.value_min is not None:
                        solver.add(var >= rule.value_min)
                    if rule.value_max is not None:
                        solver.add(var <= rule.value_max)

        # Check validity
        if solver.check() == sat:
            return ValidationResult(is_valid=True)

        # If invalid, find which rules were violated
        violations = self._find_violations(issue_id, proposals, relevant_rules)

        # Find nearest valid solution
        suggestion = self._find_nearest_valid(issue_id, proposals, relevant_rules)

        return ValidationResult(
            is_valid=False,
            violations=violations,
            suggestion=suggestion,
        )

    def _find_violations(
        self,
        issue_id: str,
        proposals: dict[str, float],
        rules: list[ConstraintRule],
    ) -> list[str]:
        """Identify which specific rules were violated."""
        violations = []

        for rule in rules:
            target_parties = rule.party_ids if rule.party_ids else list(proposals.keys())
            values = [proposals[pid] for pid in target_parties if pid in proposals]

            if not values:
                continue

            if rule.rule_type == RuleType.SUM_EQUALS:
                total = sum(values)
                if abs(total - rule.value) > 0.01:
                    violations.append(
                        f"{rule.description} — got {total:.1f}, need exactly {rule.value}"
                    )

            elif rule.rule_type == RuleType.SUM_MAX:
                total = sum(values)
                if total > rule.value + 0.01:
                    violations.append(
                        f"{rule.description} — got {total:.1f}, max is {rule.value}"
                    )

            elif rule.rule_type == RuleType.SUM_MIN:
                total = sum(values)
                if total < rule.value - 0.01:
                    violations.append(
                        f"{rule.description} — got {total:.1f}, min is {rule.value}"
                    )

            elif rule.rule_type == RuleType.MIN_VALUE:
                for pid in target_parties:
                    if pid in proposals and proposals[pid] < rule.value - 0.01:
                        violations.append(
                            f"{rule.description} — {pid} has {proposals[pid]:.1f}"
                        )

            elif rule.rule_type == RuleType.MAX_VALUE:
                for pid in target_parties:
                    if pid in proposals and proposals[pid] > rule.value + 0.01:
                        violations.append(
                            f"{rule.description} — {pid} has {proposals[pid]:.1f}"
                        )

        return violations

    def _find_nearest_valid(
        self,
        issue_id: str,
        proposals: dict[str, float],
        rules: list[ConstraintRule],
    ) -> dict[str, float] | None:
        """
        Use Z3 Optimize to find the nearest valid solution.
        Minimizes total change from original proposals.
        """
        optimizer = Optimize()

        # Create variables
        z3_vars = {}
        for party_id in proposals:
            z3_vars[party_id] = Real(party_id)

        # Apply all constraints
        for rule in rules:
            target_parties = rule.party_ids if rule.party_ids else list(proposals.keys())
            target_vars = [z3_vars[pid] for pid in target_parties if pid in z3_vars]

            if not target_vars:
                continue

            if rule.rule_type == RuleType.SUM_EQUALS:
                optimizer.add(Sum(target_vars) == rule.value)

            elif rule.rule_type == RuleType.SUM_MAX:
                optimizer.add(Sum(target_vars) <= rule.value)

            elif rule.rule_type == RuleType.SUM_MIN:
                optimizer.add(Sum(target_vars) >= rule.value)

            elif rule.rule_type == RuleType.MIN_VALUE:
                for var in target_vars:
                    optimizer.add(var >= rule.value)

            elif rule.rule_type == RuleType.MAX_VALUE:
                for var in target_vars:
                    optimizer.add(var <= rule.value)

            elif rule.rule_type == RuleType.RANGE:
                for var in target_vars:
                    if rule.value_min is not None:
                        optimizer.add(var >= rule.value_min)
                    if rule.value_max is not None:
                        optimizer.add(var <= rule.value_max)

        # Minimize total deviation from original proposals
        # Z3 Optimize doesn't support abs() directly, so we use two variables per party
        deviations = []
        for party_id, original_value in proposals.items():
            pos_dev = Real(f"{party_id}_pos_dev")
            neg_dev = Real(f"{party_id}_neg_dev")
            optimizer.add(pos_dev >= 0)
            optimizer.add(neg_dev >= 0)
            optimizer.add(z3_vars[party_id] - original_value == pos_dev - neg_dev)
            deviations.append(pos_dev + neg_dev)

        optimizer.minimize(Sum(deviations))

        if optimizer.check() == sat:
            model = optimizer.model()
            suggestion = {}
            for party_id in proposals:
                val = model[z3_vars[party_id]]
                # Convert Z3 rational to float
                if val is not None:
                    suggestion[party_id] = float(val.as_fraction().numerator) / float(
                        val.as_fraction().denominator
                    )
                else:
                    suggestion[party_id] = proposals[party_id]
            return suggestion

        return None

    def format_for_prompt(self, issue_id: str) -> str:
        """
        Format constraints as instructions for the agent's LLM prompt.
        Tells the agent what rules they must follow.
        """
        relevant = [r for r in self.rules if r.issue_id == issue_id]

        if not relevant:
            return ""

        lines = ["CONSTRAINTS FOR THIS ISSUE (you MUST follow these):"]
        for rule in relevant:
            lines.append(f"  - {rule.description}")

        return "\n".join(lines)

    def format_all_for_prompt(self) -> str:
        """Format all constraints across all issues for the agent prompt."""
        if not self.has_rules:
            return ""

        # Group by issue
        issues_seen = {}
        for rule in self.rules:
            if rule.issue_id not in issues_seen:
                issues_seen[rule.issue_id] = []
            issues_seen[rule.issue_id].append(rule.description)

        lines = ["MATHEMATICAL CONSTRAINTS (your proposals MUST satisfy these):"]
        for issue_id, descriptions in issues_seen.items():
            for desc in descriptions:
                lines.append(f"  - {desc}")

        return "\n".join(lines)