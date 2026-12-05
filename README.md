# Custom Textbooks

Personal reference books kept as self-contained HTML pages. Each page is one subject: open it in a browser to get a contents menu, search, and collapsible sections.

Clone the repo and open a file locally. GitHub’s file view shows the HTML source; the page layout is what you see in a browser.

## Books

| Subject | Page |
| --- | --- |
| AWS | [AWS/AWS.html](AWS/AWS.html) |
| Azure | [AZURE/AZURE_CLOUD.html](AZURE/AZURE_CLOUD.html) |
| REDACTED Azure control panel | [AZURE/REDACTED_AZURE.html](AZURE/REDACTED_AZURE.html) |
| AZ-900 practice quiz (compute and networking) | [AZURE/az900-compute-networking-quiz.html](AZURE/az900-compute-networking-quiz.html) |
| Calculus | [CALCULUS/calculus.html](CALCULUS/calculus.html) |
| Git and versioning | [GITHUB/GITHUB.html](GITHUB/GITHUB.html) |
| Keras | [Keras/KERAS.html](Keras/KERAS.html) |
| Linear algebra | [LINEAR_ALGEBRA/linear_algebra.html](LINEAR_ALGEBRA/linear_algebra.html) |
| Machine learning | [MACHINE_LEARNING/ML.html](MACHINE_LEARNING/ML.html) |
| Security tools for Ubuntu | [SECURITY/security.html](SECURITY/security.html) |
| Startup engineering and venture capital | [STARTUP/startup.html](STARTUP/startup.html) |
| Ubuntu | [UBUNTU/ubuntu.html](UBUNTU/ubuntu.html) |

The machine-learning folder also has an interview practice pack in [MACHINE_LEARNING/eci_builder_ii_prep](MACHINE_LEARNING/eci_builder_ii_prep/README.md).

## Startup book

The startup page is generated from Markdown.

1. Edit [STARTUP/STARTUP.md](STARTUP/STARTUP.md).
2. From `STARTUP/`, run `python3 _md_to_html.py`.

That rewrites `STARTUP/startup.html`.

## Publishing

[scripts/publish-s3.sh](scripts/publish-s3.sh) syncs this folder to an existing S3 bucket and sets it as a static website. The bucket must already exist.

```bash
scripts/publish-s3.sh BUCKET [REGION]
```
