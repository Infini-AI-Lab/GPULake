#!/bin/bash
# Oracle: the baseline engine itself (passes the gate, reward ~1.0).
cat > /app/serve.sh <<'S'
#!/bin/bash
exec python3 /app/baseline/server.py
S
chmod +x /app/serve.sh
