import os

files = os.listdir('test')
# print(files)

for i in range(len(files)):
    f = files[i]
    a=f.replace('moc','dcm')
    old_path = os.path.join('test', files[i])
    new_path = os.path.join('test', a)
    os.rename(old_path,new_path)

new_files = os.listdir('test')
print(new_files)