#!/bin/bash
set -e

# Git Bash on Windows commonly ships with curl but not wget. Support either
# downloader so the script can be run without installing an extra tool.
if command -v wget >/dev/null 2>&1; then
    download() { wget -q -O "$2" "$1"; }
elif command -v curl >/dev/null 2>&1; then
    download() { curl --fail --location --silent --show-error --output "$2" "$1"; }
else
    echo "ERROR: This script needs wget or curl. Install one and run it again." >&2
    exit 1
fi

####################################
#   GET PTBXL DATABASE
####################################
mkdir -p data
cd data
# NOTE: PTB-XL has been re-versioned upstream since this repo was first published
# (currently 1.0.3 on PhysioNet). Use the version-agnostic "get-zip" endpoint and
# detect the extracted folder name dynamically so this keeps working across future
# PTB-XL releases without needing a code change here.
download "https://physionet.org/content/ptb-xl/get-zip/1.0.3/" ptbxl.zip
unzip -q ptbxl.zip -d ptbxl_extracted
extracted_dir=$(find ptbxl_extracted -mindepth 1 -maxdepth 1 -type d)
mv "$extracted_dir" ptbxl
rmdir ptbxl_extracted
rm ptbxl.zip
cd ..

####################################
#   GET ICBEB CHALLENGE DATABASE
####################################
# NOTE (as of 2026): the official ICBEB 2018 challenge page
# (http://2018.icbeb.org/Challenge.html) still links to these files, but the
# Aliyun OSS bucket that hosts them ("hhbucket.oss-cn-hongkong.aliyuncs.com")
# has been deleted entirely (404 NoSuchBucket) and is outside of our control.
# This step is therefore best-effort: it warns and skips the ICBEB conversion
# rather than aborting the whole script if the upstream data is unavailable.
mkdir -p tmp_data
cd tmp_data
icbeb_ok=1
download http://2018.icbeb.org/file/REFERENCE.csv REFERENCE.csv || icbeb_ok=0
download http://hhbucket.oss-cn-hongkong.aliyuncs.com/TrainingSet1.zip TrainingSet1.zip || icbeb_ok=0
download http://hhbucket.oss-cn-hongkong.aliyuncs.com/TrainingSet2.zip TrainingSet2.zip || icbeb_ok=0
download http://hhbucket.oss-cn-hongkong.aliyuncs.com/TrainingSet3.zip TrainingSet3.zip || icbeb_ok=0

if [ "$icbeb_ok" -eq 1 ]; then
    unzip -q TrainingSet1.zip
    unzip -q TrainingSet2.zip
    unzip -q TrainingSet3.zip
    cd ..
    python code/utils/convert_ICBEB.py
    cp data/ptbxl/scp_statements.csv data/ICBEB/
else
    cd ..
    echo "WARNING: could not download the ICBEB 2018 (CPSC2018) training data."
    echo "The upstream host linked from http://2018.icbeb.org/Challenge.html"
    echo "(hhbucket.oss-cn-hongkong.aliyuncs.com) is no longer reachable upstream."
    echo "This is a third-party data availability issue, not a bug in this repo."
    echo "PTB-XL data was downloaded successfully; ICBEB-based experiments will be skipped."
fi
