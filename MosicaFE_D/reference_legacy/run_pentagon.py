from vem_t import convergence_study, make_mesh, plot_mesh

plot_mesh(make_mesh("pentagon", 8), "outputs/pentagon_mesh.png")
convergence_study("pentagon", (8, 16, 32, 64), output_csv="outputs/pentagon.csv")
