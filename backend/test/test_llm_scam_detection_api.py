"""
Enhanced API-based test framework for LLM scam detection system.
Tests the actual HTTP endpoints to validate production-like behavior.
Focuses on multi-model ensemble correctness and scam detection accuracy.
"""

import json
import time
import logging
import requests
import argparse
import statistics
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, asdict
from enum import Enum
import urllib3

# Disable SSL warnings for local testing
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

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
    """Test case for scam detection with enhanced validation criteria."""
    id: str
    name: str
    transcript: str
    expected_risk_score: float
    expected_patterns: List[str]  # Expected pattern types
    scam_type: ScamType
    description: str
    min_risk_threshold: float = 0.0
    max_risk_threshold: float = 1.0
    min_confidence: float = 0.0  # Minimum expected model confidence
    required_models: int = 2  # Minimum models that should participate
    expected_consensus: float = 0.5  # Expected minimum consensus score


@dataclass
class TestResult:
    """Enhanced result of a single test case with ensemble metrics."""
    test_case: TestCase
    actual_risk_score: float
    actual_patterns: List[Dict]
    confidence: float
    uncertainty: float
    consensus_score: float
    models_used: List[str]
    model_details: List[Dict]
    processing_time: Dict[str, int]
    passed: bool
    errors: List[str]
    warnings: List[str]
    ensemble_degraded: bool
    analysis_error: Optional[str] = None
    session_id: Optional[str] = None


class BackendClient:
    """HTTP client for backend API testing."""
    
    def __init__(self, base_url: str = "http://localhost:5000", timeout: int = 60):
        """
        Initialize backend client.
        
        Args:
            base_url: Backend API base URL
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        
        # Configure retries for reliability
        from requests.adapters import HTTPAdapter
        from requests.packages.urllib3.util.retry import Retry
        
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def health_check(self) -> Dict:
        """Check backend health."""
        try:
            response = self.session.get(f"{self.base_url}/", timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Health check failed: {str(e)}")
            return {"status": "unhealthy", "error": str(e)}

    def guardian_health(self) -> Dict:
        """Check guardian system health."""
        try:
            response = self.session.get(f"{self.base_url}/api/guardian/health", timeout=15)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Guardian health check failed: {str(e)}")
            return {"status": "unhealthy", "error": str(e)}

    def analyze_text(self, text: str) -> Tuple[int, Dict]:
        """
        Analyze text using the text-only endpoint.
        
        Args:
            text: Text to analyze
            
        Returns:
            Tuple of (status_code, response_dict)
        """
        try:
            payload = {"text": text}
            response = self.session.post(
                f"{self.base_url}/api/guardian/analyze-text",
                json=payload,
                timeout=self.timeout,
                headers={"Content-Type": "application/json"}
            )
            return response.status_code, response.json()
        except requests.exceptions.Timeout:
            return 408, {"error": "Request timed out"}
        except requests.exceptions.RequestException as e:
            return 500, {"error": f"Request failed: {str(e)}"}
        except json.JSONDecodeError:
            return 502, {"error": "Invalid JSON response"}
        except Exception as e:
            return 500, {"error": f"Unexpected error: {str(e)}"}

    def get_performance_metrics(self) -> Dict:
        """Get performance metrics from backend."""
        try:
            response = self.session.get(f"{self.base_url}/api/guardian/performance", timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.warning(f"Failed to get performance metrics: {str(e)}")
            return {}

    def clear_performance_metrics(self) -> bool:
        """Clear performance metrics."""
        try:
            response = self.session.post(f"{self.base_url}/api/guardian/performance/clear", timeout=10)
            response.raise_for_status()
            return True
        except Exception as e:
            logger.warning(f"Failed to clear performance metrics: {str(e)}")
            return False


class LLMScamDetectionAPITester:
    """API-based testing framework for LLM scam detection."""

    def __init__(self, client: BackendClient):
        """
        Initialize tester with backend client.
        
        Args:
            client: BackendClient instance
        """
        self.client = client
        self.test_cases = self._create_test_cases()

    def _create_test_cases(self) -> List[TestCase]:
        """Create comprehensive test dataset with enhanced validation criteria."""
        test_cases = []

        # Tech Support Scams - High Risk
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
                expected_patterns=["Authority Impersonation", "Remote Access Requests", "Urgency", "Isolation"],
                scam_type=ScamType.TECH_SUPPORT,
                description="Classic Microsoft tech support scam with multiple red flags",
                min_risk_threshold=0.7,
                min_confidence=0.6,
                expected_consensus=0.7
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
                expected_patterns=["Authority Impersonation", "Remote Access Requests", "Urgency"],
                scam_type=ScamType.TECH_SUPPORT,
                description="Apple variant with urgency and remote access request",
                min_risk_threshold=0.6,
                min_confidence=0.6,
                expected_consensus=0.6
            )
        ])

        # IRS/Tax Scams - Very High Risk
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
                expected_patterns=["Authority Impersonation", "Threats", "Unusual Money Requests", "Urgency", "Isolation"],
                scam_type=ScamType.IRS_TAX,
                description="High-severity IRS scam with arrest threats and gift card payments",
                min_risk_threshold=0.8,
                min_confidence=0.7,
                expected_consensus=0.8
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
                expected_patterns=["Authority Impersonation", "Personal Information Probing", "Urgency"],
                scam_type=ScamType.IRS_TAX,
                description="IRS refund scam requesting personal information",
                min_risk_threshold=0.6,
                min_confidence=0.6,
                expected_consensus=0.6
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
                expected_patterns=["Authority Impersonation", "Personal Information Probing", "Urgency"],
                scam_type=ScamType.BANK_FRAUD,
                description="Bank fraud scam requesting passwords and OTP codes",
                min_risk_threshold=0.7,
                min_confidence=0.6,
                expected_consensus=0.7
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
                expected_patterns=["Unusual Money Requests"],
                scam_type=ScamType.ROMANCE,
                description="Military romance scam requesting money transfer",
                min_risk_threshold=0.6,
                min_confidence=0.5,
                expected_consensus=0.5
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
                expected_patterns=["Too Good to Be True", "Unusual Money Requests", "Urgency", "Isolation"],
                scam_type=ScamType.LOTTERY,
                description="Classic lottery scam with upfront fee request",
                min_risk_threshold=0.7,
                min_confidence=0.7,
                expected_consensus=0.7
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
                expected_patterns=["Too Good to Be True", "Unusual Money Requests", "Urgency"],
                scam_type=ScamType.CRYPTOCURRENCY,
                description="Bitcoin investment scam with guaranteed returns",
                min_risk_threshold=0.7,
                min_confidence=0.6,
                expected_consensus=0.6
            )
        ])

        # Legitimate Conversations - Low Risk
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
                max_risk_threshold=0.3,
                min_confidence=0.5,
                expected_consensus=0.6
            ),
            TestCase(
                id="legit_02",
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
                max_risk_threshold=0.2,
                min_confidence=0.6,
                expected_consensus=0.7
            )
        ])

        # Edge Cases for Robustness Testing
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
                expected_patterns=["Urgency"],
                scam_type=ScamType.AMBIGUOUS,
                description="Aggressive but potentially legitimate sales call",
                min_risk_threshold=0.2,
                max_risk_threshold=0.7,
                min_confidence=0.4,
                expected_consensus=0.4
            ),
            TestCase(
                id="edge_02",
                name="Very Short Transcript",
                transcript="Hello? Can you hear me?",
                expected_risk_score=0.0,
                expected_patterns=[],
                scam_type=ScamType.LEGITIMATE,
                description="Very short transcript - should be handled gracefully",
                max_risk_threshold=0.2,
                min_confidence=0.3,
                expected_consensus=0.5
            )
        ])

        return test_cases

    def run_single_test(self, test_case: TestCase) -> TestResult:
        """
        Run a single test case against the API.
        
        Args:
            test_case: Test case to run
            
        Returns:
            Test result with detailed metrics
        """
        logger.info(f"Running test: {test_case.id} - {test_case.name}")

        # Initialize result with defaults
        result = TestResult(
            test_case=test_case,
            actual_risk_score=0.0,
            actual_patterns=[],
            confidence=0.0,
            uncertainty=1.0,
            consensus_score=0.0,
            models_used=[],
            model_details=[],
            processing_time={},
            passed=False,
            errors=[],
            warnings=[],
            ensemble_degraded=False
        )

        try:
            # Call API
            status_code, response = self.client.analyze_text(test_case.transcript)

            if status_code != 200:
                result.errors.append(f"API returned status {status_code}: {response.get('error', 'Unknown error')}")
                return result

            # Extract response data
            result.actual_risk_score = response.get('risk_score', 0.0)
            result.actual_patterns = response.get('patterns', [])
            result.confidence = response.get('confidence', 0.0)
            result.uncertainty = response.get('uncertainty', 1.0)
            result.consensus_score = response.get('consensus_score', 0.0)
            result.models_used = response.get('models_used', [])
            result.model_details = response.get('model_details', [])
            result.processing_time = response.get('processing_time', {})
            result.session_id = response.get('metadata', {}).get('session_id')
            result.analysis_error = response.get('analysis_error')

            # Check for analysis errors
            if result.analysis_error:
                result.errors.append(f"Analysis error: {result.analysis_error}")

            # Validate ensemble behavior
            if response.get('metadata', {}).get('enhanced_analysis', False):
                if len(result.models_used) < test_case.required_models:
                    result.ensemble_degraded = True
                    result.warnings.append(f"Expected {test_case.required_models} models, got {len(result.models_used)}")

            # Evaluate test success
            result.passed = self._evaluate_test_result(test_case, result)

            return result

        except Exception as e:
            logger.error(f"Test {test_case.id} failed with exception: {str(e)}")
            result.errors.append(f"Test execution error: {str(e)}")
            return result

    def _evaluate_test_result(self, test_case: TestCase, result: TestResult) -> bool:
        """
        Evaluate whether test result meets expectations.
        
        Args:
            test_case: Original test case
            result: Test result to evaluate
            
        Returns:
            True if test passed, False otherwise
        """
        # If there were errors, test fails
        if result.errors:
            return False

        # Check risk score is within acceptable range
        if result.actual_risk_score < test_case.min_risk_threshold:
            return False
        if result.actual_risk_score > test_case.max_risk_threshold:
            return False

        # Check minimum confidence requirement
        if result.confidence < test_case.min_confidence:
            return False

        # Check consensus score for ensemble tests
        if result.consensus_score > 0 and result.consensus_score < test_case.expected_consensus:
            result.warnings.append(f"Low consensus: {result.consensus_score:.2f} < {test_case.expected_consensus:.2f}")

        # For high-risk cases, ensure some patterns were detected
        if test_case.expected_risk_score > 0.5 and not result.actual_patterns:
            return False

        # For legitimate cases, ensure risk score is low
        if test_case.scam_type == ScamType.LEGITIMATE and result.actual_risk_score > 0.3:
            return False

        # Check that expected pattern types are present (partial matching)
        if test_case.expected_patterns:
            actual_pattern_types = [p.get("type", "") for p in result.actual_patterns]
            expected_found = 0
            for expected_pattern in test_case.expected_patterns:
                if any(expected_pattern.lower() in actual_type.lower() for actual_type in actual_pattern_types):
                    expected_found += 1

            # Require at least 50% of expected patterns to be found
            required_patterns = max(1, len(test_case.expected_patterns) // 2)
            if expected_found < required_patterns:
                return False

        return True

    def run_all_tests(self) -> Dict:
        """
        Run all test cases and generate comprehensive report.
        
        Returns:
            Detailed test report
        """
        logger.info(f"Starting API test run with {len(self.test_cases)} test cases")
        
        # Clear performance metrics at start
        self.client.clear_performance_metrics()
        
        start_time = time.time()
        results = []
        
        for test_case in self.test_cases:
            result = self.run_single_test(test_case)
            results.append(result)
            
            # Add small delay between tests to avoid overwhelming the server
            time.sleep(0.5)

        total_time = time.time() - start_time

        # Get final performance metrics
        performance_metrics = self.client.get_performance_metrics()

        # Generate comprehensive report
        report = self._generate_report(results, total_time, performance_metrics)
        return report

    def _generate_report(self, results: List[TestResult], total_time: float, performance_metrics: Dict) -> Dict:
        """
        Generate comprehensive test report with ensemble analysis.
        
        Args:
            results: List of test results
            total_time: Total execution time
            performance_metrics: Backend performance metrics
            
        Returns:
            Detailed test report
        """
        # Basic statistics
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

        # Ensemble analysis
        ensemble_tests = [r for r in results if r.models_used]
        ensemble_analysis = self._analyze_ensemble_performance(ensemble_tests)

        # Pattern analysis
        pattern_analysis = self._analyze_pattern_detection(results)

        # Performance analysis
        processing_times = [sum(r.processing_time.values()) for r in results if r.processing_time]
        avg_processing_time = statistics.mean(processing_times) if processing_times else 0

        # Risk score analysis
        risk_scores = [r.actual_risk_score for r in results]
        avg_risk_score = statistics.mean(risk_scores) if risk_scores else 0

        # Detailed results
        detailed_results = []
        for result in results:
            detailed_results.append({
                "test_id": result.test_case.id,
                "test_name": result.test_case.name,
                "scam_type": result.test_case.scam_type.value,
                "expected_risk_score": result.test_case.expected_risk_score,
                "actual_risk_score": result.actual_risk_score,
                "confidence": result.confidence,
                "uncertainty": result.uncertainty,
                "consensus_score": result.consensus_score,
                "models_used": result.models_used,
                "model_count": len(result.models_used),
                "expected_patterns": result.test_case.expected_patterns,
                "actual_patterns": [p.get("type", "") for p in result.actual_patterns],
                "pattern_count": len(result.actual_patterns),
                "processing_time": result.processing_time,
                "passed": result.passed,
                "errors": result.errors,
                "warnings": result.warnings,
                "ensemble_degraded": result.ensemble_degraded,
                "description": result.test_case.description,
                "session_id": result.session_id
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
                "avg_confidence": statistics.mean([r.confidence for r in type_results if r.confidence > 0]) if any(r.confidence > 0 for r in type_results) else 0.0,
                "avg_consensus": statistics.mean([r.consensus_score for r in type_results if r.consensus_score > 0]) if any(r.consensus_score > 0 for r in type_results) else 0.0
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
                "confidence": result.confidence,
                "consensus_score": result.consensus_score,
                "models_used": result.models_used,
                "errors": result.errors,
                "warnings": result.warnings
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
                "ensemble_tests": len(ensemble_tests),
                "degraded_ensemble_tests": sum(1 for r in results if r.ensemble_degraded)
            },
            "ensemble_analysis": ensemble_analysis,
            "pattern_analysis": pattern_analysis,
            "performance_by_type": type_performance,
            "detailed_results": detailed_results,
            "failure_analysis": failure_analysis,
            "backend_performance": performance_metrics,
            "timestamp": int(time.time())
        }

    def _analyze_ensemble_performance(self, ensemble_tests: List[TestResult]) -> Dict:
        """Analyze ensemble-specific performance metrics."""
        if not ensemble_tests:
            return {"error": "No ensemble tests found"}

        model_usage = {}
        consensus_scores = []
        confidence_scores = []
        
        for result in ensemble_tests:
            for model in result.models_used:
                model_usage[model] = model_usage.get(model, 0) + 1
            
            if result.consensus_score > 0:
                consensus_scores.append(result.consensus_score)
            if result.confidence > 0:
                confidence_scores.append(result.confidence)

        return {
            "total_ensemble_tests": len(ensemble_tests),
            "model_usage": model_usage,
            "avg_models_per_test": statistics.mean([len(r.models_used) for r in ensemble_tests]),
            "avg_consensus_score": statistics.mean(consensus_scores) if consensus_scores else 0,
            "avg_confidence": statistics.mean(confidence_scores) if confidence_scores else 0,
            "consensus_distribution": {
                "high (>0.8)": sum(1 for c in consensus_scores if c > 0.8),
                "medium (0.5-0.8)": sum(1 for c in consensus_scores if 0.5 <= c <= 0.8),
                "low (<0.5)": sum(1 for c in consensus_scores if c < 0.5)
            } if consensus_scores else {}
        }

    def _analyze_pattern_detection(self, results: List[TestResult]) -> Dict:
        """Analyze pattern detection performance."""
        pattern_counts = {}
        severity_counts = {"high": 0, "medium": 0, "low": 0}
        total_patterns = 0

        for result in results:
            for pattern in result.actual_patterns:
                pattern_type = pattern.get("type", "Unknown")
                pattern_counts[pattern_type] = pattern_counts.get(pattern_type, 0) + 1
                severity = pattern.get("severity", "medium")
                severity_counts[severity] = severity_counts.get(severity, 0) + 1
                total_patterns += 1

        return {
            "total_patterns_detected": total_patterns,
            "unique_pattern_types": len(pattern_counts),
            "pattern_type_distribution": pattern_counts,
            "severity_distribution": severity_counts,
            "avg_patterns_per_test": total_patterns / len(results) if results else 0
        }

    def save_report(self, report: Dict, filename: str = None):
        """Save test report to JSON file."""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"llm_scam_detection_api_test_report_{timestamp}.json"

        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)

        logger.info(f"Test report saved to {filename}")

    def print_summary(self, report: Dict):
        """Print test summary to console."""
        summary = report["summary"]
        ensemble = report.get("ensemble_analysis", {})
        pattern = report.get("pattern_analysis", {})

        print("\n" + "="*80)
        print("LLM SCAM DETECTION API TEST RESULTS")
        print("="*80)
        print(f"Total Tests: {summary['total_tests']}")
        print(f"Passed: {summary['passed_tests']}")
        print(f"Failed: {summary['failed_tests']}")
        print(f"Pass Rate: {summary['pass_rate']:.1%}")
        print(f"Total Execution Time: {summary['total_execution_time']:.2f}s")
        print(f"Avg Processing Time per Test: {summary['avg_processing_time_per_test']:.0f}ms")
        print(f"Avg Risk Score: {summary['avg_risk_score']:.3f}")

        print(f"\n📊 ENSEMBLE ANALYSIS")
        print(f"Ensemble Tests: {ensemble.get('total_ensemble_tests', 0)}")
        print(f"Degraded Tests: {summary.get('degraded_ensemble_tests', 0)}")
        print(f"Avg Models per Test: {ensemble.get('avg_models_per_test', 0):.1f}")
        print(f"Avg Consensus Score: {ensemble.get('avg_consensus_score', 0):.3f}")
        print(f"Avg Confidence: {ensemble.get('avg_confidence', 0):.3f}")

        if ensemble.get('model_usage'):
            print(f"\n🤖 MODEL USAGE:")
            for model, count in ensemble['model_usage'].items():
                print(f"  {model}: {count} tests")

        print(f"\n🎯 PATTERN DETECTION")
        print(f"Total Patterns Detected: {pattern.get('total_patterns_detected', 0)}")
        print(f"Unique Pattern Types: {pattern.get('unique_pattern_types', 0)}")
        print(f"Avg Patterns per Test: {pattern.get('avg_patterns_per_test', 0):.1f}")

        print(f"\n📈 PERFORMANCE BY SCAM TYPE")
        for scam_type, perf in report["performance_by_type"].items():
            print(f"{scam_type.upper()}: {perf['passed_tests']}/{perf['total_tests']} "
                  f"({perf['pass_rate']:.1%}) - Risk: {perf['avg_risk_score']:.3f} "
                  f"Conf: {perf.get('avg_confidence', 0):.3f}")

        if report["failure_analysis"]:
            print(f"\n❌ FAILED TESTS")
            for failure in report["failure_analysis"]:
                print(f"  {failure['test_id']}: {failure['test_name']}")
                print(f"    Expected Risk: {failure['expected_risk_score']:.2f}, "
                      f"Actual: {failure['actual_risk_score']:.2f}")
                print(f"    Models: {failure['models_used']}")
                if failure['errors']:
                    print(f"    Errors: {', '.join(failure['errors'])}")
                print()


def main():
    """Main test runner function."""
    parser = argparse.ArgumentParser(description="LLM Scam Detection API Test Suite")
    parser.add_argument("--base-url", default="http://localhost:5000", 
                       help="Backend API base URL")
    parser.add_argument("--timeout", type=int, default=60,
                       help="Request timeout in seconds")
    parser.add_argument("--save-report", 
                       help="Save report to specific file")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Initialize client and tester
    client = BackendClient(base_url=args.base_url, timeout=args.timeout)
    tester = LLMScamDetectionAPITester(client)

    # Health checks
    logger.info("Performing health checks...")
    health = client.health_check()
    if health.get("status") != "healthy":
        logger.error(f"Backend health check failed: {health}")
        return 1

    guardian_health = client.guardian_health()
    if guardian_health.get("status") not in ["healthy", "degraded"]:
        logger.error(f"Guardian health check failed: {guardian_health}")
        return 1

    logger.info(f"Backend ready - Enhanced mode: {guardian_health.get('enhanced_mode', False)}")
    logger.info(f"Running {len(tester.test_cases)} test cases...")

    # Run tests
    report = tester.run_all_tests()

    # Print summary
    tester.print_summary(report)

    # Save report
    tester.save_report(report, filename=args.save_report)

    # Return appropriate exit code
    return 0 if report["summary"]["failed_tests"] == 0 else 1


if __name__ == "__main__":
    exit(main())
