"""Upload one small text file to a Colab session. usage: CS=session up.py LOCAL REMOTE"""
import os, subprocess, sys
subprocess.run(['colab', 'upload', '-s', os.environ['CS'], sys.argv[1], sys.argv[2]], stdin=subprocess.DEVNULL, timeout=90)
