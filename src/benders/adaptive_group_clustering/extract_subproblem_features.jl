function extract_subproblem_features(
    subop_sol::Dict, subproblems, W::Vector{Int}, setup::Dict, reshape_wide_func, output_path;
    v::Bool=false,
    lambda_idx_keep::Union{Nothing,Vector{Int}}=nothing,
    co2_lambda_idxs::Union{Nothing,Vector{Int}}=nothing,
    co2_scale_repeats::Int=0
)


    if v
        println("=== Extract and Combine Benders Subproblem Features ===")
        base = joinpath(output_path, "subproblem_results")
        isdir(base) || mkpath(base)
    end

    feature_cfg = get(setup, "GroupCutFeatures", Dict{Symbol,Any}())

    include_lambda   = get(feature_cfg, "IncludeLambdas", 1) == 1
    include_op_cost  = get(feature_cfg, "IncludeOpCost",  1) == 1
    include_dispatch = get(feature_cfg, "IncludeDispatch", 0) == 1
    first_w = first(W)

    # ======================================================================
    # 1. FEATURE BLOCK ALLOCATION (IF-END PATTERN)
    # ======================================================================

    # ------------------ LAMBDA BLOCK ------------------
    X_lambda = nothing
    if include_lambda
        if v
		    println("Including lambda features")
        end
        dim_lambda = length(subop_sol[first_w].lambda)

        idx_keep = (lambda_idx_keep === nothing) ? collect(1:dim_lambda) : lambda_idx_keep
        lambda_cols = Symbol.("lambda_" .* string.(idx_keep))

        if v
            println("Lambda columns used for clustering: $(lambda_cols)")
        end

        X_lambda = DataFrame(; (col => Float64[] for col in lambda_cols)...)
        
    end

    # ------------------ COST BLOCK --------------------
    X_cost = nothing
    if include_op_cost
        if v
		    println("Including cost features")
        end
        X_cost = DataFrame(cost = Float64[])
    end

    # ------------------ DISPATCH BLOCK ----------------
    X_dispatch = nothing
    dispatch_cfg_dict = nothing
    if include_dispatch
        if v
		    println("Including dispatch time-series features")
        end

		X_dispatch = DataFrame()

        dispatch_cfg_raw = setup["DispatchFeatures"]
		dispatch_cfg_dict = Dict{String, Dict{String, Int}}()

		for (commodity_sym, assets_namedtuple) in pairs(dispatch_cfg_raw)
			asset_dict = Dict{String, Int}()
			for (asset_sym, include_flag) in pairs(assets_namedtuple)
				asset_dict[String(asset_sym)] = include_flag
			end
			dispatch_cfg_dict[String(commodity_sym)] = asset_dict
		end
    end

    # ======================================================================
    # 2. LOOP THROUGH SUBPROBLEMS
    # ======================================================================
    for (i, w) in enumerate(W)

        if v
            w_folder = joinpath(base, "w_$w")
            isdir(w_folder) || mkpath(w_folder)
        end

		# ---------------- LAMBDA ----------------
		if include_lambda
            λ = subop_sol[w].lambda
            idx_keep = (lambda_idx_keep === nothing) ? collect(eachindex(λ)) : lambda_idx_keep
            push!(X_lambda, permutedims([λ[i] for i in idx_keep]))            
            
            if v
                idx_keep = (lambda_idx_keep === nothing) ? collect(eachindex(λ)) : lambda_idx_keep
                df = DataFrame((Symbol("lambda_$j") => λ[j] for j in idx_keep)...)
                CSV.write(joinpath(w_folder, "lambda_block.csv"), df)                
            end
		end

        # ---------------- COST ------------------
        if include_op_cost
            c = subop_sol[w].op_cost
            push!(X_cost, (; cost = c))

            if v
                CSV.write(joinpath(w_folder, "cost_block.csv"), DataFrame(cost=[c]))
            end
        end

        # ---------------- DISPATCH --------------
        if include_dispatch

            combined_df = DataFrame()

            for (commodity, asset_cfg) in dispatch_cfg_dict
                for (asset_type, include_flag) in asset_cfg
                    include_flag == 1 || continue

                    df_wide = extract_dispatch_timeseries_for_asset(
                        subop_sol[w].dispatch,
                        commodity,
                        asset_type,
                        reshape_wide_func
                    )
                    
                    if nrow(df_wide) == 0
                        continue
                    end

                    df_temp = copy(df_wide)
                    for col in names(df_temp)[2:end]
                        rename!(df_temp, col => "$(col)_$(commodity)_$(asset_type)")
                    end

                    if ncol(combined_df) == 0
                        combined_df = df_temp
                    else
                        combined_df = innerjoin(
                            combined_df, df_temp;
                            on = :time,
                            makeunique = true
                        )
                    end
                end
            end

            if v
                # Write combined df
                CSV.write(joinpath(w_folder, "dispatch_block.csv"), combined_df)
            end

			# Append to master dispatch df
			if isempty(X_dispatch)
				X_dispatch = combined_df
			else
				X_dispatch = vcat(X_dispatch, combined_df; cols = :union)
			end

		end
    end

    # ======================================================================
    # 2.5 CO2 DUAL SCALING: duplicate CO2 lambda columns for weighted clustering
    # ======================================================================
    if include_lambda && X_lambda !== nothing && co2_lambda_idxs !== nothing && co2_scale_repeats > 1
        #println("[CO2 Scaling Debug] Before duplication: X_lambda size = $(size(X_lambda)), columns = $(names(X_lambda))")

        for idx in co2_lambda_idxs
            col_name = Symbol("lambda_$idx")
            if hasproperty(X_lambda, col_name)
                for rep in 2:co2_scale_repeats
                    X_lambda[!, Symbol("lambda_$(idx)_scaled_$(rep)")] = X_lambda[!, col_name]
                end
            end
        end

        #println("[CO2 Scaling Debug] After duplication: X_lambda size = $(size(X_lambda)), columns = $(names(X_lambda))")
        #println("[CO2 Scaling Debug] First few rows:")
        #show(stdout, first(X_lambda, min(5, nrow(X_lambda))); allcols=true)
        #println()

        # Write scaled lambda to CSV for inspection
        #scaled_csv = joinpath(output_path, "X_lambda_co2_scaled.csv")
        #CSV.write(scaled_csv, X_lambda)
        #println("[CO2 Scaling Debug] Written to $scaled_csv")
    end

    # Remove :time column but keep DataFrame
    if include_dispatch
        select!(X_dispatch, Not(:time))
        
        if v
            CSV.write(joinpath(base, "dispatch.csv"), X_dispatch)
        end
    end

    if v
        if include_op_cost
            CSV.write(joinpath(base, "cost.csv"), X_cost)
        end

        if include_lambda
            CSV.write(joinpath(base, "lambda.csv"), X_lambda)
        end

        println("X_lambda size = $(X_lambda===nothing ? "nothing" : size(X_lambda))")
        println("X_cost   size = $(X_cost===nothing ? "nothing" : size(X_cost))")
        println("X_disp   size = $(X_dispatch===nothing ? "nothing" : size(X_dispatch))")
    end

	# ---------------------------------------------------------
    # Concatenate the feature dataframes together
    # ---------------------------------------------------------

    # Helper: expand a DataFrame by repeating rows
    function expand_df_by_hours(df::DataFrame, hours::Int)
        idx = repeat(1:nrow(df), inner=hours)
        return df[idx, :]
    end

    # =========================================================
    # Case 1: NO dispatch → subperiod-level features only
    # =========================================================
    if X_dispatch === nothing
           
        dfs = DataFrame[]
        if X_lambda !== nothing push!(dfs, X_lambda) end
        if X_cost   !== nothing push!(dfs, X_cost) end
    
        @assert !isempty(dfs) "No features available."
    
        SubproblemFeatureDF = hcat(dfs...; makeunique=true)

        # WRITE THE SAME FILE AS DISPATCH CASE
        n_subperiods = length(W)
        hours_per_subperiod = 1

        # Debug: write clustering input for inspection

        if v
            println("Dispatch missing → using subperiod-level features only.")
            println("SubproblemFeatureDF size = $(size(SubproblemFeatureDF)) (subperiod-level)")
            CSV.write(joinpath(output_path, "SubproblemFeatureDF.csv"), SubproblemFeatureDF)
        end

        return SubproblemFeatureDF, n_subperiods, hours_per_subperiod
    end   

    # =========================================================
    # Case 2: Dispatch EXISTS → hourly expansion required
    # =========================================================

    n_subperiods = length(W)

    system_sub_1 = subproblems[first_w][:system_local]
    td = system_sub_1.time_data[:Electricity]

    hours_per_subperiod = length(td.subperiods[1])

    if v
        println("Dispatch present → expanding subperiod features to hourly resolution")
        println("Inferred hours_per_subperiod = $hours_per_subperiod")
    end

    dfs = DataFrame[]

    # -----------------------------
    # Expand lambda
    # -----------------------------
    if X_lambda !== nothing
        if v
            println("Expanding λ block → $hours_per_subperiod×")
        end
        X_lambda_expanded = expand_df_by_hours(X_lambda, hours_per_subperiod)
        push!(dfs, X_lambda_expanded)
    end

    # -----------------------------
    # Expand cost
    # -----------------------------
    if X_cost !== nothing
        if v
            println("Expanding cost block → $hours_per_subperiod×")
        end
        X_cost_expanded = expand_df_by_hours(X_cost, hours_per_subperiod)
        push!(dfs, X_cost_expanded)
    end

    # -----------------------------
    # Dispatch block (already hourly)
    # -----------------------------
    @assert X_dispatch !== nothing "Internal error: dispatch block missing"
    push!(dfs, X_dispatch)

    # -----------------------------
    # Combine FEATURES (DataFrame hcat)
    # -----------------------------
    SubproblemFeatureDF = hcat(dfs...)

    if v
        CSV.write(joinpath(output_path, "SubproblemFeatureDF.csv"), SubproblemFeatureDF)
        println("SubproblemFeatureDF size = $(size(SubproblemFeatureDF))")
        println("=== Completed ===") 
        println()
    end

    return SubproblemFeatureDF, n_subperiods, hours_per_subperiod
end