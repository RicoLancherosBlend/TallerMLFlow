#!/bin/bash
# Make predictions via the model serving REST API
# Usage: ./predict.sh <csv_file>
# Example: ./predict.sh test.csv

CSV_FILE=${1:-test.csv}

if [ ! -f "$CSV_FILE" ]; then
    echo "Error: File '$CSV_FILE' not found"
    exit 1
fi

echo "Sending predictions request for: $CSV_FILE"
echo "---"

curl -s -X POST http://localhost:1234/invocations \
    -H "Content-Type: text/csv" \
    --data-binary @"$CSV_FILE"

echo ""
