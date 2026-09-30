from vem_t import convergence_study, make_mesh, plot_mesh

plot_mesh(make_mesh("triangle", 8), "outputs/triangle_mesh.png")
convergence_study("triangle", (8, 16, 32, 64), output_csv="outputs/triangle.csv")
