# Istruzioni per la Creazione delle Istanze

Per creare queste istanze, segui i passaggi qui sotto. Assicurati di aprire WSL nella cartella `goto`, che è la stessa in cui si trova questo file README.

## Passaggi da Seguire

1. **Aggiorna i pacchetti**:
   ```bash
   sudo apt update
   ```

2. **Installa tcsh**:
   ```bash
   sudo apt install tcsh
   ```

3. **Installa gli strumenti di sviluppo**:
   ```bash
   sudo apt install build-essential
   ```

4. **Compila il file `goto.c`**:
   ```bash
   gcc -o src/goto src/goto.c -lm
   ```

5. **Rendi eseguibile lo script `batch`**:
   ```bash
   chmod +x batch
   ```

6. **Esegui lo script `batch`**:
   ```bash
   ./batch
   ```

## Note

- Assicurati di avere i permessi necessari per eseguire i comandi sopra.
- Se hai bisogno di ulteriori informazioni, consulta la documentazione o chiedi supporto.