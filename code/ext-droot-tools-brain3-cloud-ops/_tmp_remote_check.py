import paramiko

HOST = '<cloud-host>'
PORT = 0
USER = 'root'
KEY = r'D:\brain3_cloud_migration\<cloud-key>'
ROOT = '/root/autodl-tmp/brain3'

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, key_filename=KEY, timeout=20, allow_agent=False, look_for_keys=False)
sftp=client.open_sftp()
sftp.put(r'D:\tools\_course22_recipe.json', ROOT+'/experiments/pretraining/course22_recipe.json')
sftp.close()
commands = [
    "cat /root/autodl-tmp/brain3/checkpoints/brain3.meta.json",
    "python -c \"import json; j=json.load(open('/root/autodl-tmp/brain3/corpus_batches/foundation_chinese_specialized_course22_20261017/tok_meta.json')); print(j['corpus_id']); print(j['quota_train_blocks']); print(j['val_blocks_interleaved_across'])\" 2>/dev/null || /root/miniconda3/bin/python -c \"import json; j=json.load(open('/root/autodl-tmp/brain3/corpus_batches/foundation_chinese_specialized_course22_20261017/tok_meta.json')); print(j['corpus_id']); print(j['quota_train_blocks']); print(j['val_blocks_interleaved_across'])\"",
]
for command in commands:
    print('\n===', command, '===')
    _, out, err = client.exec_command(command, timeout=120)
    print(out.read().decode('utf-8', 'replace'), end='')
    e = err.read().decode('utf-8', 'replace')
    if e:
        print(e, end='')
    code = out.channel.recv_exit_status()
    if code:
        raise SystemExit(code)
client.close()


















