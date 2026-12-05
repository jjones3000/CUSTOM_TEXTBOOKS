#!/usr/bin/env bash
# Publish this folder as an Amazon S3 static website.
# index.html is the index document. error.html is the error document.
#
# Usage:
#   scripts/publish-s3.sh BUCKET [REGION]
#
# The bucket must already exist. The site is served from the S3 website
# endpoint, not the REST endpoint. Example:
#   http://BUCKET.s3-website-us-east-1.amazonaws.com
#
# A public website also needs Block Public Access turned off for bucket
# policies, plus a bucket policy that allows s3:GetObject. Set PUBLIC=1
# to apply that policy. That makes every uploaded object world-readable.
set -euo pipefail

BUCKET="${1:-}"
REGION="${2:-us-east-1}"
if [[ -z "$BUCKET" ]]; then
  echo "Usage: scripts/publish-s3.sh BUCKET [REGION]" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

aws s3 sync "$ROOT" "s3://${BUCKET}" \
  --region "$REGION" \
  --exclude ".git/*" \
  --exclude ".env" \
  --exclude ".env.*" \
  --exclude "scripts/*" \
  --exclude "**/__pycache__/*" \
  --exclude "**/*.pyc" \
  --exclude "**/*Zone.Identifier"

aws s3 website "s3://${BUCKET}" \
  --region "$REGION" \
  --index-document index.html \
  --error-document error.html

if [[ "${PUBLIC:-}" == "1" ]]; then
  aws s3api put-bucket-policy --region "$REGION" --bucket "$BUCKET" --policy "$(cat <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "PublicReadWebsite",
      "Effect": "Allow",
      "Principal": "*",
      "Action": "s3:GetObject",
      "Resource": "arn:aws:s3:::${BUCKET}/*"
    }
  ]
}
EOF
)"
fi

echo "Website endpoint (open this, not the REST URL):"
echo "http://${BUCKET}.s3-website-${REGION}.amazonaws.com"
