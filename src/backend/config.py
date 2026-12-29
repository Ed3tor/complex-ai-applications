"""A szolgáltatások címei; alapértelmezés szerint a docker-compose hálózat nevei."""
import os

MONGO_URI = os.getenv("MONGO_URI", "mongodb://mongo:27017")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://neo4j:7687")
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://prometheus:9090")
GRAFANA_URL = os.getenv("GRAFANA_URL", "http://grafana:3000")
