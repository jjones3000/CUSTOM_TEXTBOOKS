# Custom Textbooks

Personal reference books kept as self-contained HTML pages. Each page is one subject: open it in a browser to get a contents menu, search, and collapsible sections.

The rendered books are published at <https://jjones3000.github.io/CUSTOM_TEXTBOOKS/>. The links below open those pages.

## Books

| Subject | Page |
| --- | --- |
| AWS | [AWS](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/AWS/AWS.html) |
| Azure | [Azure](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/AZURE/AZURE_CLOUD.html) |
| REDACTED Azure control panel | [REDACTED Azure](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/AZURE/REDACTED_AZURE.html) |
| AZ-900 practice quiz (compute and networking) | [AZ-900 quiz](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/AZURE/az900-compute-networking-quiz.html) |
| Calculus | [Calculus](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/CALCULUS/calculus.html) |
| Git and versioning | [Git](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/GITHUB/GITHUB.html) |
| Keras | [Keras](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/Keras/KERAS.html) |
| Linear algebra | [Linear algebra](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/LINEAR_ALGEBRA/linear_algebra.html) |
| Machine learning | [Machine learning](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/MACHINE_LEARNING/ML.html) |
| Security tools for Ubuntu | [Security](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/SECURITY/security.html) |
| Startup engineering and venture capital | [Startup](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/STARTUP/startup.html) |
| Ubuntu | [Ubuntu](https://jjones3000.github.io/CUSTOM_TEXTBOOKS/UBUNTU/ubuntu.html) |

## Publishing

[scripts/publish-s3.sh](scripts/publish-s3.sh) syncs this folder to an existing S3 bucket and sets it as a static website. The bucket must already exist.

```bash
scripts/publish-s3.sh BUCKET [REGION]
```
