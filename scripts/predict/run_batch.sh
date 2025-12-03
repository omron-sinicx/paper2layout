#!/bin/bash
set -e

IO_ROOT=$1        # path/to/batches
INPUT_FILE_PATH="$IO_ROOT/batch_input.jsonl"
OUTPUT_FILE_PATH="$IO_ROOT/batch_output.jsonl"
BATCH_ID_FILE="$IO_ROOT/batch_id.txt"

if [ ! -f $BATCH_ID_FILE ]; then
  echo "Uploading $INPUT_FILE_PATH..."
  FILE_ID=$(curl -s https://api.openai.com/v1/files \
    -H "Authorization: Bearer $OPENAI_API_KEY" \
    -F purpose=batch \
    -F file=@"$INPUT_FILE_PATH" | jq -r '.id')

  echo "$FILE_ID" > "$IO_ROOT/file_id.txt"
  echo "Uploaded file_id: $FILE_ID"

  echo "Submitting batch job..."
  RESPONSE=$(curl -s https://api.openai.com/v1/batches \
    -H "Authorization: Bearer $OPENAI_API_KEY" \
    -H "Content-Type: application/json" \
    -d "{
      \"input_file_id\": \"$FILE_ID\",
      \"endpoint\": \"/v1/chat/completions\",
      \"completion_window\": \"24h\"
    }")
  BATCH_ID=$(echo "$RESPONSE" | jq -r '.id')
  echo "$BATCH_ID" > "$BATCH_ID_FILE"
  echo "Submitted batch_id: $BATCH_ID"
fi

BATCH_ID=$(cat "$BATCH_ID_FILE")

echo "Waiting for batch to complete..."
while true; do
  RESPONSE=$(curl -s https://api.openai.com/v1/batches/$BATCH_ID \
    -H "Authorization: Bearer $OPENAI_API_KEY")

  if ! STATUS=$(echo "$RESPONSE" | jq -r '.status'); then
    echo "Error: Invalid JSON or network failure. Exiting."
    echo "$RESPONSE"
    exit 1
  fi

  if [ -z "$STATUS" ] || [ "$STATUS" == "null" ]; then
    echo "Batch ID not found or invalid. Exiting."
    exit 1
  elif [ "$STATUS" == "completed" ]; then
    break
  elif [ "$STATUS" == "failed" ]; then
    echo "Batch failed. Exiting."
    exit 1
  elif [ "$STATUS" == "null" ]; then
    echo "Batch ID not found or invalid. Exiting."
    exit 1
  elif [ "$STATUS" == "expired" ]; then
    echo "Batch has expired. Exiting."
    exit 1
  elif [ "$STATUS" == "cancelled" ]; then
    echo "Batch was cancelled. Exiting."
    exit 1
  fi
  sleep 60
done

echo "Fetching output_file_id..."
OUTPUT_FILE_ID=$(curl -s https://api.openai.com/v1/batches/$BATCH_ID \
  -H "Authorization: Bearer $OPENAI_API_KEY" | jq -r '.output_file_id')
echo "$OUTPUT_FILE_ID" > "$IO_ROOT/output_file_id.txt"
echo "Output file ID: $OUTPUT_FILE_ID"

echo "Downloading output to $OUTPUT_FILE_PATH"
curl -s https://api.openai.com/v1/files/$OUTPUT_FILE_ID/content \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  --output "$OUTPUT_FILE_PATH"

echo "Done. Output saved to $OUTPUT_FILE_PATH"
