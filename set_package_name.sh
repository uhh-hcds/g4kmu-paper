#!/bin/bash
# Script to change to replace the name of this package in all files and directory names.

# Important: Execute this script from the root directory of your repository at the
# very beginning of your project. You should not use this later on in order to avoid
# unwanted text replacement (e. g. when you used your package name in a different
# place than in imports).

# Usage: set_package_name.sh newpackagename

new_name=$1
old_name="g4k"


# rename directories
find . -depth -type d -name "$old_name" -execdir mv {} $new_name \;

# rename package in files
grep -rl $old_name . | xargs sed -i -e "s/$old_name/$new_name/g"
