function clustering_benders(output_path, setup::Dict, hours_per_subperiod, ClusteringInputDF, NClusters; v::Bool=false)

    # Extract key parameters
    nReps = setup["nReps"]
    ClusterMethod = setup["ClusterMethod"]

    # Run clustering
    cluster_results = []
    
    if v
        println("=== Clustering Benders Subproblems According to Extracted Features ===")
        println("Method: ", ClusterMethod)
        println("Total number of groups: ", NClusters)
    end

    setup["TimestepsPerRepPeriod"] = hours_per_subperiod

    push!(cluster_results, cluster(output_path, setup, ClusterMethod, ClusteringInputDF, NClusters, nReps, v=v))

    # Interpret Final Clustering Result
    R = last(cluster_results)[1]  # Cluster Object
    A = last(cluster_results)[2]  # Assignments
    W = last(cluster_results)[3]  # Weights
    M = last(cluster_results)[4]  # Centers or Medoids
    DistMatrix = last(cluster_results)[5]  # Pairwise distances
    autoencoder_training_time = last(cluster_results)[6]
    clustering_time = last(cluster_results)[7]

    A = Int.(A)
    M = Int.(M)

    if v
        println("=== Completed ===") 
        println()
    end

    return (A, M, W, autoencoder_training_time, clustering_time)
end
