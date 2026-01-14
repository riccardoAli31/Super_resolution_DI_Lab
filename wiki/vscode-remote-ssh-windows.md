# JUWELS Cluster in VS Code via Remote-SSH on Windows 11

## Prerequisites

Enable OpenSSH under Settings → System → Optional Features → View Features → See available features → OpenSSH *

Source: https://www.purdue.edu/science/scienceit/ssh-keys-windows.html

## Setup Steps

### 1. Generate SSH Key

Open Terminal or PowerShell and run:
```powershell
ssh-keygen -a 100 -t ed25519
```
- Enter a sensible path and passphrase when prompted

### 2. Add SSH Key to JuDoor

1. Go to [JuDoor](https://judoor.fz-juelich.de/)
2. Select the right system
3. Add your public SSH key
4. Add the suggested "from=" restriction
5. **Wait full 15 minutes** for the key to propagate

### 3. Configure VS Code

#### Install Extension
- Install the "Remote-SSH" extension in VS Code

#### Configure SSH
1. Press `Ctrl + Shift + P`
2. Select "Remote-SSH: Open SSH Configuration File..."
3. Enter this template and adjust with your username:

```ssh-config
Host juwels
  HostName juwels-cluster.fz-juelich.de
  IdentityFile .ssh\id_ed25519
  User username
  IdentitiesOnly yes
  MACs hmac-sha2-256-etm@openssh.com,hmac-sha2-512-etm@openssh.com
  Ciphers aes256-ctr,aes192-ctr,aes128-ctr
```

### 4. Connect to JUWELS

1. Press `Ctrl + Shift + P`
2. Select "Remote-SSH: Connect to Host..."
3. Choose `juwels`
4. Accept all prompts
5. Enter SSH passphrase
6. Enter 6-digit code from 2FA app
7. If failure: wait a few minutes, then retry connecting

## Troubleshooting

### "Corrupted MAC on input" Error

**Issue:**
Windows OpenSSH 9.5 (using LibreSSL 3.8.2) has a compatibility issue with the umac-128-etm@openssh.com MAC algorithm when connecting to the remote OpenSSH 8.7 server, causing "Corrupted MAC on input" errors.

**Fix:**
The connection works when forcing hmac-sha2-256-etm MAC and aes256-ctr cipher. Add explicit cipher and MAC algorithm preferences to `~/.ssh/config` for the juwels host:

```ssh-config
MACs hmac-sha2-256-etm@openssh.com,hmac-sha2-512-etm@openssh.com
Ciphers aes256-ctr,aes192-ctr,aes128-ctr
```

These algorithms are supported by both client and server and work correctly. VS Code Remote-SSH should connect successfully using these settings.
