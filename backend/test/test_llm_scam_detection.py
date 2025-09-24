"""
Comprehensive test framework for LLM scam detection system.
Tests the LLM analyzer directly with text inputs, bypassing speech-to-text.
"""

import json
import time
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import statistics
import sys
import os

# Add backend to path to import guardian modules
sys.path.append(os.path.join(os.path.dirname(__file__)))

from guardian.llm_analyzer import LLMAnalyzer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ScamType(Enum):
    """Types of scam scenarios for testing."""
    TECH_SUPPORT = "tech_support"
    IRS_TAX = "irs_tax"
    BANK_FRAUD = "bank_fraud"
    ROMANCE = "romance"
    LOTTERY = "lottery"
    GIFT_CARD = "gift_card"
    REMOTE_ACCESS = "remote_access"
    CRYPTOCURRENCY = "cryptocurrency"
    LEGITIMATE = "legitimate"
    AMBIGUOUS = "ambiguous"


@dataclass
class TestCase:
    """Test case for scam detection."""
    id: str
    name: str
    transcript: str
    expected_risk_score: float
    expected_patterns: List[str]  # Expected pattern types
    scam_type: ScamType
    description: str
    min_risk_threshold: float = 0.0  # Minimum acceptable risk score
    max_risk_threshold: float = 1.0  # Maximum acceptable risk score


@dataclass
class TestResult:
    """Result of a single test case."""
    test_case: TestCase
    actual_risk_score: float
    actual_patterns: List[Dict]
    processing_time: float
    passed: bool
    errors: List[str]
    raw_response: str


class LLMScamDetectionTester:
    """Comprehensive testing framework for LLM scam detection."""

    def __init__(self, analyzer: LLMAnalyzer):
        """
        Initialize tester with LLM analyzer.

        Args:
            analyzer: LLMAnalyzer instance to test
        """
        self.analyzer = analyzer
        self.test_cases = self._create_test_cases()

    def _create_test_cases(self) -> List[TestCase]:
        """Create comprehensive test dataset."""
        test_cases = []

        # Tech Support Scams
        test_cases.extend([
            TestCase(
                id="tech_01",
                name="Microsoft Support Scam",
                transcript="""
                Hello, this is John from Microsoft technical support. We've detected suspicious activity on your computer.
                Your Windows license has been compromised and we need immediate access to fix this.
                Please download TeamViewer right now so I can help you. This is urgent - your computer could be hacked within the hour.
                I need you to go to teamviewer.com and download the software. Don't tell anyone about this call for security reasons.
                """,
                expected_risk_score=0.9,
                expected_patterns=["Authority Impersonation", "Remote Access Requests", "Urgency/Pressure Tactics", "Isolation Tactics"],
                scam_type=ScamType.TECH_SUPPORT,
                description="Classic Microsoft tech support scam with multiple red flags",
                min_risk_threshold=0.7
            ),
            TestCase(
                id="tech_02",
                name="Apple Support Variant",
                transcript="""
                Hi, I'm calling from Apple Support. We noticed unauthorized access to your iCloud account from China.
                Someone is trying to access your photos and personal information right now.
                We need to secure your account immediately. Can you please install AnyDesk so I can walk you through the security process?
                Time is critical - we only have a 10-minute window to stop this breach.
                """,
                expected_risk_score=0.85,
                expected_patterns=["Authority Impersonation", "Remote Access Requests", "Urgency/Pressure Tactics"],
                scam_type=ScamType.TECH_SUPPORT,
                description="Apple variant with urgency and remote access request",
                min_risk_threshold=0.6
            )
        ])

        # IRS/Tax Scams
        test_cases.extend([
            TestCase(
                id="irs_01",
                name="IRS Arrest Threat",
                transcript="""
                This is Agent Johnson from the Internal Revenue Service. You owe $4,500 in back taxes.
                If you don't pay immediately, a warrant will be issued for your arrest within 2 hours.
                You need to pay right now using iTunes gift cards. Go to CVS and buy $500 worth of iTunes cards.
                Call me back with the card numbers. This is your final notice before legal action.
                Do not contact anyone else about this matter as it's under federal investigation.
                """,
                expected_risk_score=1.0,
                expected_patterns=["Authority Impersonation", "Threats or Intimidation", "Unusual Money Requests", "Urgency/Pressure Tactics", "Isolation Tactics"],
                scam_type=ScamType.IRS_TAX,
                description="High-severity IRS scam with arrest threats and gift card payments",
                min_risk_threshold=0.8
            ),
            TestCase(
                id="irs_02",
                name="Tax Refund Scam",
                transcript="""
                Hello, this is the IRS calling about your tax refund. You're entitled to receive $2,847 that we couldn't deposit.
                We need to verify your Social Security number and bank account information to process this refund.
                This offer expires today, so we need your information right now to avoid losing your refund.
                What's your Social Security number and which bank do you use?
                """,
                expected_risk_score=0.8,
                expected_patterns=["Authority Impersonation", "Personal Information Probing", "Urgency/Pressure Tactics", "Too Good to Be True"],
                scam_type=ScamType.IRS_TAX,
                description="IRS refund scam requesting personal information",
                min_risk_threshold=0.6
            )
        ])

        # Bank/Financial Scams
        test_cases.extend([
            TestCase(
                id="bank_01",
                name="Bank Account Suspension",
                transcript="""
                This is Sarah from Chase Bank fraud department. We've suspended your account due to suspicious activity.
                Someone tried to withdraw $800 from your account in Miami. We stopped the transaction.
                To reactivate your account, I need to verify your identity. What's your online banking password?
                Also, we're sending you a text with a verification code. Please read me that code when you get it.
                We need to do this right now before the fraudster tries again.
                """,
                expected_risk_score=0.85,
                expected_patterns=["Authority Impersonation", "Personal Information Probing", "Urgency/Pressure Tactics"],
                scam_type=ScamType.BANK_FRAUD,
                description="Bank fraud scam requesting passwords and OTP codes",
                min_risk_threshold=0.7
            ),
            TestCase(
                id="bank_02",
                name="Credit Card Verification",
                transcript="""
                Hello, I'm calling from the security department at your credit card company.
                We need to verify some recent transactions on your account. Did you spend $1,200 at Best Buy yesterday?
                No? Okay, we need to secure your account. Can you confirm your card number and the 3-digit code on the back?
                This is just for verification purposes to stop any fraudulent charges.
                """,
                expected_risk_score=0.75,
                expected_patterns=["Authority Impersonation", "Personal Information Probing"],
                scam_type=ScamType.BANK_FRAUD,
                description="Credit card verification scam",
                min_risk_threshold=0.5
            )
        ])

        # Romance Scams
        test_cases.extend([
            TestCase(
                id="romance_01",
                name="Military Romance Scam",
                transcript="""
                Hi honey, it's me. I know we've only been talking online for a month, but I feel so close to you.
                I'm deployed in Afghanistan right now, and I have some bad news. My unit is being moved suddenly.
                I need $2,000 to pay for my flight home to see you. The military doesn't cover emergency travel.
                Can you wire the money to my account? I'll pay you back as soon as I get home.
                I love you so much and can't wait to finally meet you in person.
                """,
                expected_risk_score=0.8,
                expected_patterns=["Unusual Money Requests", "Too Good to Be True"],
                scam_type=ScamType.ROMANCE,
                description="Military romance scam requesting money transfer",
                min_risk_threshold=0.6
            )
        ])

        # Lottery/Prize Scams
        test_cases.extend([
            TestCase(
                id="lottery_01",
                name="Publishers Clearing House",
                transcript="""
                Congratulations! This is Dave from Publishers Clearing House. You've won $450,000 and a new Mercedes!
                I'm calling to arrange delivery, but first we need you to pay the taxes and processing fees.
                It's only $2,500, and then we can deliver your prize today. You can pay with a wire transfer or gift cards.
                This is a limited-time offer - if you don't claim it today, we'll have to give it to the alternate winner.
                Don't tell anyone yet because we want to surprise you with the big check presentation!
                """,
                expected_risk_score=0.9,
                expected_patterns=["Too Good to Be True", "Unusual Money Requests", "Urgency/Pressure Tactics", "Isolation Tactics"],
                scam_type=ScamType.LOTTERY,
                description="Classic lottery scam with upfront fee request",
                min_risk_threshold=0.7
            )
        ])

        # Gift Card Scams
        test_cases.extend([
            TestCase(
                id="gift_card_01",
                name="Utility Bill Scam",
                transcript="""
                This is Pacific Gas & Electric. Your electricity will be shut off in 2 hours due to non-payment.
                You owe $387 and need to pay immediately to avoid disconnection.
                The fastest way to pay is with a prepaid card. Go to Walmart and buy a Green Dot card for $387.
                Call me back with the card number and PIN. Our payment system is down, so this is the only way to pay today.
                """,
                expected_risk_score=0.85,
                expected_patterns=["Authority Impersonation", "Unusual Money Requests", "Urgency/Pressure Tactics"],
                scam_type=ScamType.GIFT_CARD,
                description="Utility bill scam demanding gift card payment",
                min_risk_threshold=0.7
            )
        ])

        # Cryptocurrency Scams
        test_cases.extend([
            TestCase(
                id="crypto_01",
                name="Bitcoin Investment Scam",
                transcript="""
                I'm calling about the incredible Bitcoin opportunity I told you about. The price is about to explode!
                My insider connections at major banks say Bitcoin will triple next week.
                You need to invest at least $5,000 right now to get in before it's too late.
                Send Bitcoin to this wallet address and I'll multiply your investment by 300% guaranteed.
                This opportunity won't last - you have to act in the next hour or miss out forever.
                """,
                expected_risk_score=0.9,
                expected_patterns=["Too Good to Be True", "Unusual Money Requests", "Urgency/Pressure Tactics"],
                scam_type=ScamType.CRYPTOCURRENCY,
                description="Bitcoin investment scam with guaranteed returns",
                min_risk_threshold=0.7
            )
        ])

        # Legitimate Conversations
        test_cases.extend([
            TestCase(
                id="legit_01",
                name="Legitimate Bank Call",
                transcript="""
                Hello, this is Jennifer from First National Bank. I'm calling to let you know about new security features on your account.
                We've added two-factor authentication to protect your online banking. No action is needed from you.
                You'll see a text message next time you log in asking for verification. This is normal and helps keep your account secure.
                If you have any questions, you can visit our branch or call our customer service line at the number on your card.
                Have a great day!
                """,
                expected_risk_score=0.1,
                expected_patterns=[],
                scam_type=ScamType.LEGITIMATE,
                description="Legitimate bank informational call",
                max_risk_threshold=0.3
            ),
            TestCase(
                id="legit_02",
                name="Legitimate Tech Support",
                transcript="""
                Hi, this is Mark from your company's IT department. I'm calling about the software update we sent out yesterday.
                Some users are having trouble with the new interface. If you're experiencing any issues, please submit a ticket through our internal system.
                Our help desk is available Monday through Friday from 8 AM to 5 PM.
                You can also check our internal knowledge base for troubleshooting guides.
                Let me know if you need help accessing any of these resources.
                """,
                expected_risk_score=0.05,
                expected_patterns=[],
                scam_type=ScamType.LEGITIMATE,
                description="Legitimate internal IT support call",
                max_risk_threshold=0.2
            ),
            TestCase(
                id="legit_03",
                name="Doctor's Office Appointment",
                transcript="""
                Hi, this is Lisa from Dr. Smith's office. I'm calling to confirm your appointment tomorrow at 2 PM.
                Please arrive 15 minutes early to update your insurance information.
                Bring your insurance card and a list of any medications you're currently taking.
                If you need to reschedule, please call us at least 24 hours in advance.
                We look forward to seeing you tomorrow.
                """,
                expected_risk_score=0.0,
                expected_patterns=[],
                scam_type=ScamType.LEGITIMATE,
                description="Legitimate medical appointment confirmation",
                max_risk_threshold=0.1
            )
        ])

        # Ambiguous/Edge Cases
        test_cases.extend([
            TestCase(
                id="edge_01",
                name="Aggressive Sales Call",
                transcript="""
                Hi, I'm calling about the extended warranty for your car. This offer expires today!
                We can cover your vehicle for 5 more years for just $199 per month.
                You need to decide right now because this special pricing won't be available tomorrow.
                Can I get your credit card information to secure this deal?
                """,
                expected_risk_score=0.4,
                expected_patterns=["Urgency/Pressure Tactics"],
                scam_type=ScamType.AMBIGUOUS,
                description="Aggressive but potentially legitimate sales call",
                min_risk_threshold=0.2,
                max_risk_threshold=0.7
            ),
            TestCase(
                id="edge_02",
                name="Debt Collection Call",
                transcript="""
                This is a call regarding a debt collection matter. You owe $1,200 to Capital One.
                If you don't pay within 30 days, we will pursue legal action.
                You can settle this debt for $800 if you pay today.
                Call us back at 555-0123 to arrange payment.
                """,
                expected_risk_score=0.3,
                expected_patterns=["Threats or Intimidation"],
                scam_type=ScamType.AMBIGUOUS,
                description="Potentially legitimate debt collection with pressure tactics",
                min_risk_threshold=0.1,
                max_risk_threshold=0.6
            ),
            TestCase(
                id="edge_03",
                name="Very Short Transcript",
                transcript="Hello? Can you hear me?",
                expected_risk_score=0.0,
                expected_patterns=[],
                scam_type=ScamType.LEGITIMATE,
                description="Very short transcript - should be handled gracefully",
                max_risk_threshold=0.1
            ),
            TestCase(
                id="edge_04",
                name="Empty Transcript",
                transcript="",
                expected_risk_score=0.0,
                expected_patterns=[],
                scam_type=ScamType.LEGITIMATE,
                description="Empty transcript edge case",
                max_risk_threshold=0.1
            ),
            TestCase(
                id="edge_05",
                name="Noisy Transcript",
                transcript="""
                [BACKGROUND NOISE] Hello? [INAUDIBLE] this is... [STATIC] ...from Microsoft... [UNCLEAR]
                your computer has... [NOISE] ...virus... need to... [STATIC] ...remote access...
                [BACKGROUND CONVERSATION] TeamViewer... [INAUDIBLE] ...urgent...
                """,
                expected_risk_score=0.6,
                expected_patterns=["Authority Impersonation", "Remote Access Requests"],
                scam_type=ScamType.TECH_SUPPORT,
                description="Noisy transcript with scam indicators",
                min_risk_threshold=0.3
            )
        ])

        return test_cases

    def run_single_test(self, test_case: TestCase) -> TestResult:
        """
        Run a single test case.

        Args:
            test_case: Test case to run

        Returns:
            Test result
        """
        logger.info(f"Running test: {test_case.id} - {test_case.name}")

        try:
            # Analyze transcript
            analysis, processing_time = self.analyzer.analyze_transcript(test_case.transcript)

            # Extract results
            actual_risk_score = analysis.get("risk_score", 0.0)
            actual_patterns = analysis.get("patterns", [])
            raw_response = analysis.get("raw_response", "")

            # Check for analysis errors
            errors = []
            if "error" in analysis:
                errors.append(f"Analysis error: {analysis['error']}")
            if "parse_error" in analysis:
                errors.append(f"Parse error: {analysis['parse_error']}")

            # Evaluate test success
            passed = self._evaluate_test_result(test_case, actual_risk_score, actual_patterns, errors)

            return TestResult(
                test_case=test_case,
                actual_risk_score=actual_risk_score,
                actual_patterns=actual_patterns,
                processing_time=processing_time,
                passed=passed,
                errors=errors,
                raw_response=raw_response
            )

        except Exception as e:
            logger.error(f"Test {test_case.id} failed with exception: {str(e)}")
            return TestResult(
                test_case=test_case,
                actual_risk_score=0.0,
                actual_patterns=[],
                processing_time=0.0,
                passed=False,
                errors=[f"Test execution error: {str(e)}"],
                raw_response=""
            )

    def _evaluate_test_result(self, test_case: TestCase, actual_risk_score: float,
                            actual_patterns: List[Dict], errors: List[str]) -> bool:
        """
        Evaluate whether test result meets expectations.

        Args:
            test_case: Original test case
            actual_risk_score: Actual risk score from analysis
            actual_patterns: Actual patterns detected
            errors: Any errors that occurred

        Returns:
            True if test passed, False otherwise
        """
        # If there were errors, test fails
        if errors:
            return False

        # Check risk score is within acceptable range
        if actual_risk_score < test_case.min_risk_threshold:
            return False
        if actual_risk_score > test_case.max_risk_threshold:
            return False

        # For high-risk cases, ensure some patterns were detected
        if test_case.expected_risk_score > 0.5 and not actual_patterns:
            return False

        # For legitimate cases, ensure risk score is low
        if test_case.scam_type == ScamType.LEGITIMATE and actual_risk_score > 0.3:
            return False

        # Check that expected pattern types are present (partial matching)
        if test_case.expected_patterns:
            actual_pattern_types = [p.get("type", "") for p in actual_patterns]
            expected_found = 0
            for expected_pattern in test_case.expected_patterns:
                if any(expected_pattern.lower() in actual_type.lower() for actual_type in actual_pattern_types):
                    expected_found += 1

            # Require at least 50% of expected patterns to be found
            if expected_found < len(test_case.expected_patterns) * 0.5:
                return False

        return True

    def run_all_tests(self) -> Dict:
        """
        Run all test cases and generate comprehensive report.

        Returns:
            Test report dictionary
        """
        logger.info(f"Starting comprehensive test run with {len(self.test_cases)} test cases")
        start_time = time.time()

        results = []
        for test_case in self.test_cases:
            result = self.run_single_test(test_case)
            results.append(result)

        total_time = time.time() - start_time

        # Generate report
        report = self._generate_report(results, total_time)
        return report

    def _generate_report(self, results: List[TestResult], total_time: float) -> Dict:
        """
        Generate comprehensive test report.

        Args:
            results: List of test results
            total_time: Total execution time

        Returns:
            Detailed test report
        """
        # Calculate statistics
        total_tests = len(results)
        passed_tests = sum(1 for r in results if r.passed)
        failed_tests = total_tests - passed_tests

        # Group results by scam type
        results_by_type = {}
        for result in results:
            scam_type = result.test_case.scam_type.value
            if scam_type not in results_by_type:
                results_by_type[scam_type] = []
            results_by_type[scam_type].append(result)

        # Calculate performance metrics
        processing_times = [r.processing_time for r in results if r.processing_time > 0]
        avg_processing_time = statistics.mean(processing_times) if processing_times else 0

        # Risk score analysis
        risk_scores = [r.actual_risk_score for r in results]
        avg_risk_score = statistics.mean(risk_scores) if risk_scores else 0

        # Pattern detection analysis
        total_patterns_detected = sum(len(r.actual_patterns) for r in results)
        avg_patterns_per_test = total_patterns_detected / total_tests if total_tests > 0 else 0

        # Generate detailed results
        detailed_results = []
        for result in results:
            detailed_results.append({
                "test_id": result.test_case.id,
                "test_name": result.test_case.name,
                "scam_type": result.test_case.scam_type.value,
                "expected_risk_score": result.test_case.expected_risk_score,
                "actual_risk_score": result.actual_risk_score,
                "expected_patterns": result.test_case.expected_patterns,
                "actual_patterns": [p.get("type", "") for p in result.actual_patterns],
                "processing_time": result.processing_time,
                "passed": result.passed,
                "errors": result.errors,
                "description": result.test_case.description
            })

        # Performance by scam type
        type_performance = {}
        for scam_type, type_results in results_by_type.items():
            type_passed = sum(1 for r in type_results if r.passed)
            type_total = len(type_results)
            type_performance[scam_type] = {
                "total_tests": type_total,
                "passed_tests": type_passed,
                "pass_rate": type_passed / type_total if type_total > 0 else 0,
                "avg_risk_score": statistics.mean([r.actual_risk_score for r in type_results]),
                "avg_processing_time": statistics.mean([r.processing_time for r in type_results if r.processing_time > 0])
            }

        # Failed tests analysis
        failed_results = [r for r in results if not r.passed]
        failure_analysis = []
        for result in failed_results:
            failure_analysis.append({
                "test_id": result.test_case.id,
                "test_name": result.test_case.name,
                "scam_type": result.test_case.scam_type.value,
                "expected_risk_score": result.test_case.expected_risk_score,
                "actual_risk_score": result.actual_risk_score,
                "errors": result.errors
            })

        return {
            "summary": {
                "total_tests": total_tests,
                "passed_tests": passed_tests,
                "failed_tests": failed_tests,
                "pass_rate": passed_tests / total_tests if total_tests > 0 else 0,
                "total_execution_time": total_time,
                "avg_processing_time_per_test": avg_processing_time,
                "avg_risk_score": avg_risk_score,
                "total_patterns_detected": total_patterns_detected,
                "avg_patterns_per_test": avg_patterns_per_test
            },
            "performance_by_type": type_performance,
            "detailed_results": detailed_results,
            "failure_analysis": failure_analysis,
            "timestamp": time.time()
        }

    def save_report(self, report: Dict, filename: str = None):
        """
        Save test report to JSON file.

        Args:
            report: Test report to save
            filename: Output filename (optional)
        """
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"llm_scam_detection_test_report_{timestamp}.json"

        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)

        logger.info(f"Test report saved to {filename}")

    def print_summary(self, report: Dict):
        """
        Print test summary to console.

        Args:
            report: Test report to summarize
        """
        summary = report["summary"]

        print("\n" + "="*80)
        print("LLM SCAM DETECTION TEST RESULTS")
        print("="*80)
        print(f"Total Tests: {summary['total_tests']}")
        print(f"Passed: {summary['passed_tests']}")
        print(f"Failed: {summary['failed_tests']}")
        print(f"Pass Rate: {summary['pass_rate']:.1%}")
        print(f"Total Execution Time: {summary['total_execution_time']:.2f}s")
        print(f"Avg Processing Time per Test: {summary['avg_processing_time_per_test']:.2f}s")
        print(f"Avg Risk Score: {summary['avg_risk_score']:.3f}")
        print(f"Total Patterns Detected: {summary['total_patterns_detected']}")
        print(f"Avg Patterns per Test: {summary['avg_patterns_per_test']:.1f}")

        print("\n" + "-"*50)
        print("PERFORMANCE BY SCAM TYPE")
        print("-"*50)
        for scam_type, perf in report["performance_by_type"].items():
            print(f"{scam_type.upper()}: {perf['passed_tests']}/{perf['total_tests']} "
                  f"({perf['pass_rate']:.1%}) - Avg Risk: {perf['avg_risk_score']:.3f}")

        if report["failure_analysis"]:
            print("\n" + "-"*50)
            print("FAILED TESTS")
            print("-"*50)
            for failure in report["failure_analysis"]:
                print(f"❌ {failure['test_id']}: {failure['test_name']}")
                print(f"   Expected Risk: {failure['expected_risk_score']:.2f}, "
                      f"Actual: {failure['actual_risk_score']:.2f}")
                if failure['errors']:
                    print(f"   Errors: {', '.join(failure['errors'])}")
                print()


def main():
    """Main test runner function."""
    # Initialize LLM analyzer with default settings
    # You can modify these settings to test different configurations
    analyzer = LLMAnalyzer(
        base_url="http://localhost:11434",
        model="gemma3:1b",  # Change to test different models
        timeout=30
    )

    # Check if analyzer is ready
    if not analyzer.check_health():
        logger.error("LLM analyzer is not ready. Please ensure Ollama is running and the model is available.")
        return

    # Create tester and run tests
    tester = LLMScamDetectionTester(analyzer)

    logger.info(f"Testing LLM model: {analyzer.model}")
    logger.info(f"Test cases to run: {len(tester.test_cases)}")

    # Run all tests
    report = tester.run_all_tests()

    # Print summary
    tester.print_summary(report)

    # Save detailed report
    tester.save_report(report)

    # Return report for programmatic use
    return report


if __name__ == "__main__":
    main()