# Procedura di deploy applicativo

Il processo di deploy avviene tramite GitHub Actions e prevede tre ambienti: sviluppo, staging e produzione.

1. Il branch `develop` viene distribuito automaticamente su **sviluppo** dopo ogni push.
2. Il branch `release` viene validato manualmente e rilasciato su **staging** tramite workflow `deploy-staging.yml`.
3. Dopo approvazione, la pipeline `deploy-prod.yml` distribuisce su **produzione**.

Tutti i segreti sono gestiti in GitHub Secrets.  
Il rollback è possibile tramite la job `revert-latest-release`.  
Tempo medio di deploy: 7 minuti.
