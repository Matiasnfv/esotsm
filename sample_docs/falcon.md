# Proyecto Falcón — Documentación interna

App de logística interna. Equipo de 4 personas, deadline en marzo.
Stack principal: Python, Postgres, ECS.

## Autenticación

Login con JWT y refresh token rotativo. Todavía no hay SSO.
El middleware valida el token en cada request y las cookies son httpOnly.

## Despliegue

CI/CD con GitHub Actions: tests, imagen Docker, push a ECR y rollout
blue/green sobre ECS. El rollback toma alrededor de dos minutos
recortando tráfico.

## Base de datos

Postgres 16.4 administrado por RDS. Las migraciones van con Alembic
en cada deploy. Backups automáticos con retención de 30 días.

## Pendientes conocidos

- Evaluar SSO (Okta) para el Q2.
- Agregar réplica de lectura para reportes.
- Documentar el runbook de incidentes.