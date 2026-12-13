// Works on Linux and Windows Jenkins agents
def run(String cmd) { if (isUnix()) { sh cmd } else { bat cmd } }

pipeline {
    agent any
    environment { IMAGE = "timetable:1.0.${env.BUILD_NUMBER}" }
    stages {
        stage('Checkout') { steps { checkout scm } }
        stage('Build image') { steps { script { run "docker build -t ${env.IMAGE} ." } } }
        stage('Test') { steps { script { run "docker run --rm ${env.IMAGE} python -m pytest -q -p no:cacheprovider" } } }
        stage('Load into Minikube') { steps { script { run "minikube image load ${env.IMAGE}" } } }
        stage('Deploy') {
            steps {
                script {
                    run "kubectl apply -f k8s/app.yaml"
                    run "kubectl set image deployment/timetable timetable=${env.IMAGE}"
                    run "kubectl rollout status deployment/timetable --timeout=180s"
                }
            }
        }
    }
}
