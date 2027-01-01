#!/usr/bin/env python3
"""A random program whose jump table got R13 as its scratch register, which the encoder could not express (01-01): jtabreg.py > file.c"""
import os, subprocess, sys
sys.stdout.write(subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fuzz_front.py"), "9622", "40"], capture_output=True, text=True, check=True).stdout)
