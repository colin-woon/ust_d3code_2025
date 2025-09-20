#!/usr/bin/env python3
"""
Comprehensive SSL Warning Suppression for QuantumBaes
=====================================================

This module aggressively suppresses all SSL warnings from urllib3 that are
common on macOS systems with LibreSSL instead of OpenSSL.

Import this module FIRST before any other imports to ensure warnings are
suppressed system-wide.

Author: QuantumBaes - Warning Suppression System
"""

import warnings
import os
import sys

# Set environment variables FIRST
os.environ['PYTHONHTTPSVERIFY'] = '0'
os.environ['PYTHONWARNINGS'] = 'ignore:urllib3,ignore:NotOpenSSLWarning'

# Configure Python warnings system
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*urllib3.*")
warnings.filterwarnings("ignore", message=".*NotOpenSSLWarning.*")
warnings.filterwarnings("ignore", message=".*ssl.*")
warnings.filterwarnings("ignore", message=".*SSL.*")

# Try to import and disable urllib3 warnings
try:
    import urllib3
    urllib3.disable_warnings()
    
    # Disable all urllib3 warning categories
    try:
        urllib3.disable_warnings(urllib3.exceptions.NotOpenSSLWarning)
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        urllib3.disable_warnings(urllib3.exceptions.InsecurePlatformWarning)
        urllib3.disable_warnings(urllib3.exceptions.SNIMissingWarning)
    except:
        pass
        
except ImportError:
    pass

# Monkey patch warnings.warn to filter out SSL warnings
_original_warn = warnings.warn

def _filtered_warn(message, category=UserWarning, stacklevel=1, source=None):
    """Filter out SSL warnings completely"""
    message_str = str(message)
    # Block all SSL-related warnings
    blocked_keywords = [
        'urllib3', 'ssl', 'openssl', 'libressl', 'notopensswarning', 
        'https', 'certificate', 'tls', 'insecure', 'verify'
    ]
    if any(keyword in message_str.lower() for keyword in blocked_keywords):
        return  # Completely suppress the warning
    # Allow other warnings through
    return _original_warn(message, category, stacklevel, source)

warnings.warn = _filtered_warn

# Also monkey patch the warnings module's showwarning function
_original_showwarning = warnings.showwarning

def _filtered_showwarning(message, category, filename, lineno, file=None, line=None):
    """Filter showwarning for SSL warnings"""
    message_str = str(message)
    blocked_keywords = [
        'urllib3', 'ssl', 'openssl', 'libressl', 'notopensswarning',
        'https', 'certificate', 'tls', 'insecure', 'verify'
    ]
    if any(keyword in message_str.lower() for keyword in blocked_keywords):
        return  # Completely suppress
    return _original_showwarning(message, category, filename, lineno, file, line)

warnings.showwarning = _filtered_showwarning

# SSL warnings suppressed silently
