from run_simulation import main

if __name__=='__main__':
    for family in ('quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4'):
        main(['--mesh',family,'-n','4','--final-time','.02'])
