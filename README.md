# Workflow CI: Telco Churn

Setiap perubahan di `MLProject/` memicu GitHub Actions untuk melatih ulang model dengan MLflow Project, menyimpan artefak ke folder `artifacts/`, lalu membuat Docker image dan mengirimnya ke Docker Hub.

Secrets yang dibutuhkan: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`.

Jalankan lokal:

    pip install -r requirements.txt
    mlflow run MLProject --env-manager=local
