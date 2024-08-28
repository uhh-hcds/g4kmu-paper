# Steps to follow

1. Make sure that you have permission to run `docker` on the workstations. Lorenzo is your friend if you do not.

2. Assuming a command line at `genial4kmu` directory, run `docker compose -f g4k/langchain_rag/compose.yaml up -d` to start docker services. Make adjustment of the path after `-f` if on a different root directory.

   It is possible that your service does not start properly because some port is already taken. In that case, change the port numbers in `compose.yaml` and also in the code (wherever you see port numbers).

3. Run everything in the `raptor_db` notebook (but pay attention to the comments to see what you want to run).

4. Run everything in the `langchain_rag` notebook UNTIL `EVALUATION`.

5. After you are done with the work, run `docker compose -f g4k/langchain_rag/compose.yaml down` to stop docker services.

## Accessing the Qdrant Dashboard

1. **Check Qdrant Container**: Run `docker ps` to check where the Qdrant container is active.

2. **Connect via SSH:**
   If Qdrant is active on `lovelace`, create an SSH tunnel with:
     ```bash
     ssh -L 6333:localhost:6333 lovelace
     ```

3. **Open the Dashboard:**
   In your browser, go to [http://localhost:6333/dashboard](http://localhost:6333/dashboard).