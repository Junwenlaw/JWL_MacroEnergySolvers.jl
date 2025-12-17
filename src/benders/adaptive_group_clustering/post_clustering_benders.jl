function post_clustering_benders(ClusteringInputDF, NClusters, A, W, M; v::Bool=false)
    
    if v
        println("=== Chronological Sorting and Mapping, Create Benders Subproblem Group Map ===")
    end

    # Orginal M is produced in alphabetical order
    # Need to identify the right data point number based on column name
    M = [parse(Int64, string(names(ClusteringInputDF)[i])) for i in M]
    
    # ClusterInputDF Ordering of All Periods
    A_Dict = Dict()   # States index of representative period within M for each period a in A
    M_Dict = Dict()   # States representative period m for each period a in A
    for i in 1:length(A)
        A_Dict[parse(Int64, string(names(ClusteringInputDF)[i]))] = A[i]
        M_Dict[parse(Int64, string(names(ClusteringInputDF)[i]))] = M[A[i]]
    end

    # Recreate A in numeric order
    labels = sort(collect(keys(A_Dict)))          # e.g., 53:104 or 1:52
    A = [A_Dict[i] for i in labels]


    # Order representative periods chronologically
    # Sort A, W, M in conjunction, chronologically by M to be consistent
    old_M = M
    df_sort = DataFrame( Weights = W, Rep_Period = M)
    sort!(df_sort, [:Rep_Period])
    W = df_sort[!, :Weights]
    M = df_sort[!, :Rep_Period]

    # Sorting the representative periods to be in chronological order
    AssignMap = Dict( i => findall(x->x==old_M[i], M)[1] for i in 1:length(M))
    A = [AssignMap[a] for a in A]

    # Make PeriodMap, maps each period to its representative period
    PeriodMap = DataFrame(Period_Index = labels,
                            Rep_Period = [M[a] for a in A],
                            Rep_Period_Index = A)

    if v
        println("\n--- After chronological sorting ---")
        println("Sorted representative periods M:")
        println(M)
        println("Updated assignments A:")
        println(A)

        println("\n--- PeriodMap (used by Benders grouping) ---")
        show(PeriodMap, allrows=true, allcols=true)
        println()

        # Sanity checks
        println("\n--- Sanity checks ---")
        println("Unique Period_Index count: ", length(unique(PeriodMap.Period_Index)))
        println("Unique Rep_Period count:  ", length(unique(PeriodMap.Rep_Period)))
        println("Min Period_Index: ", minimum(PeriodMap.Period_Index))
        println("Max Period_Index: ", maximum(PeriodMap.Period_Index))
        println("=== Completed post_clustering_benders ===\n")
    end

    return A, W, M, PeriodMap
end
