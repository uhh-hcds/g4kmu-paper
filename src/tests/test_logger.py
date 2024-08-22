import unittest
from unittest.mock import MagicMock, patch

from g4k.shared.logger import Logger


class TestLogger(unittest.TestCase):
    def setUp(self):
        """Set up common test resources."""
        self.log_file = "test.log"
        self.mock_logger = MagicMock()
        self.mock_get_logger = patch(
            "g4k.shared.logger.logging.getLogger", autospec=True
        ).start()
        self.mock_get_logger.return_value = self.mock_logger
        self.logger = Logger(self.log_file)

    def tearDown(self):
        """Stop all patches."""
        patch.stopall()

    def test_debug_logging(self):
        """Test the debug logging method."""
        self.logger.debug("Debug message")
        self.mock_logger.debug.assert_called_once_with("Debug message")

    def test_info_logging(self):
        """Test the info logging method."""
        self.logger.info("Info message")
        self.mock_logger.info.assert_called_once_with("Info message")

    def test_warning_logging(self):
        """Test the warning logging method."""
        self.logger.warning("Warning message")
        self.mock_logger.warning.assert_called_once_with("Warning message")

    def test_error_logging(self):
        """Test the error logging method."""
        self.logger.error("Error message")
        self.mock_logger.error.assert_called_once_with("Error message")

    def test_critical_logging(self):
        """Test the critical logging method."""
        self.logger.critical("Critical message")
        self.mock_logger.critical.assert_called_once_with("Critical message")


if __name__ == "__main__":
    unittest.main()
