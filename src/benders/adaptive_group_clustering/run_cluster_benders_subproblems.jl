function run_clustering_benders_subproblems(
    BendersNumGroups::Int, subop_sol::Dict, subproblems,
    period_to_subproblem_map::Dict{Int,Vector{Int}}, setup::Dict,
    reshape_wide_func, output_path; v::Bool=false,
    lambda_idx_keep::Union{Nothing,Vector{Int}}=nothing,
    co2_lambda_idxs::Union{Nothing,Vector{Int}}=nothing,
    co2_scale_repeats::Int=0
)

    group_map = Dict{Int, Dict{Int, Vector{Int}}}()
    M_map = Dict{Int, Any}()

    autoencoder_training_time = 0.0
    clustering_time = 0.0

    for s in sort(collect(keys(period_to_subproblem_map)))

        # All subproblems in this period
        W_s_all = sort(period_to_subproblem_map[s])
        isempty(W_s_all) && continue

        # Split into feasible / infeasible for this period
        feasible_ws   = [w for w in W_s_all if subop_sol[w].theta_coeff == 1]

        if v
            infeasible_ws = [w for w in W_s_all if subop_sol[w].theta_coeff == 0]
            println("Period $s has subproblems: $(W_s_all)")
            println("  Feasible (θ=1):   $(feasible_ws)")
            println("  Infeasible (θ=0): $(infeasible_ws)")
        end

        # If no feasible subproblems, skip clustering for this period
        if isempty(feasible_ws)
            @warn "No feasible subproblems in period $s. Skipping clustering for this period."
            continue
        end

        # Number of clusters cannot exceed number of FEASIBLE subproblems
        NClusters = min(BendersNumGroups, length(feasible_ws))

        if NClusters < BendersNumGroups
            @warn "Period $s: reducing number of groups from $BendersNumGroups to $NClusters due to limited feasible subproblems."
        end

		# Extract and build subproblem features dataframe from subproblem results (cost, lambda, dispatch)
		SubproblemFeatureDF, n_subperiods, hours_per_subperiod = extract_subproblem_features(subop_sol, subproblems, feasible_ws, setup, reshape_wide_func, output_path; v=v, lambda_idx_keep=lambda_idx_keep, co2_lambda_idxs=co2_lambda_idxs, co2_scale_repeats=co2_scale_repeats)
	
		# Preprocess subperiod feature dataframe for clustering (drop constant columns, normalize, reshape into TDR-like clustering dimensions)
		ClusteringInputDF = pre_clustering_benders(SubproblemFeatureDF, feasible_ws, n_subperiods, hours_per_subperiod, setup, output_path; v=v)

        # Cluster subproblems into NClusters based on user defined features 
        (A, M, W, autoencoder_training_time_s, clustering_time_s) = clustering_benders(output_path, setup, hours_per_subperiod, ClusteringInputDF, NClusters; v=v)

        # Obtain grouping map for subproblem clustering
        (A, W, M, PeriodMap) = post_clustering_benders(ClusteringInputDF, NClusters, A, W, M, v=v)

        group_map[s] = build_group_map_from_period_map(PeriodMap)

        M_map[s] = M

        if autoencoder_training_time_s == "NA"
            autoencoder_training_time_s = 0.0
        end

        autoencoder_training_time += autoencoder_training_time_s
        clustering_time += clustering_time_s
    end

    if v
        print_group_map(group_map)
    end

    return (M_map, group_map, autoencoder_training_time, clustering_time)
end