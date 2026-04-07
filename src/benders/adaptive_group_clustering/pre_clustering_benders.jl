function pre_clustering_benders(df::DataFrame, feasible_ws::Vector{Int}, n_subperiods, hours_per_subperiod, setup::Dict, output_path; v::Bool=false)

    if v
        println("=== Remove Const Columns, Normalize, and Reshape Extracted Subproblem Features ===")
    end

    ScalingMethod = setup["ScalingMethod"]
    colnames = names(df)

    # ----------------------------------------------------
    # Remove constant columns
    # ----------------------------------------------------
    non_constant_cols = [
        c for c in colnames if std(skipmissing(df[!, c])) > 1e-6
    ]

    df_filtered = df[:, non_constant_cols]

    if v
        println("Initial feature matrix size = $(size(df))")
        println("Removed $(length(colnames) - length(non_constant_cols)) constant columns")
        println("Filtered df size = $(size(df_filtered))")
    end

    # ----------------------------------------------------
    # Normalize or standardize
    # ----------------------------------------------------
    ColNames = names(df_filtered)
    Nhours   = nrow(df_filtered)

    # Replace missings with zeros
    df_filtered = coalesce.(df_filtered, 0.0)

    # Force column types to Float64
    df_filtered = mapcols(x -> Float64.(x), df_filtered)

    if ScalingMethod == "N"
        normProfiles = [StatsBase.transform(fit(UnitRangeTransform, df_filtered[!, c]),df_filtered[!, c]) for c in ColNames]
    elseif ScalingMethod == "S"
        normProfiles = [StatsBase.transform(fit(ZScoreTransform, df_filtered[!, c]),df_filtered[!, c]) for c in ColNames]
    else
        @warn "Invalid scaling '$ScalingMethod'. Using Normalization."
        normProfiles = [StatsBase.transform(fit(UnitRangeTransform, df_filtered[!, c]), df_filtered[!, c]) for c in ColNames]
    end

    AnnualTSeriesNormalized = DataFrame(Dict(ColNames[i] => normProfiles[i] for i in 1:length(ColNames)))

    if v
        CSV.write(joinpath(output_path, "AnnualTSeriesNormalized.csv"), AnnualTSeriesNormalized)
        println("Reshaping using hours_per_period = $hours_per_subperiod")
        println("Number of subperiods = $n_subperiods")
    end

    # ----------------------------------------------------
    # RESHAPE INTO (features × hours_per_subperiod) × (#subproblems)
    # ----------------------------------------------------

    # Add group index
    AnnualTSeriesNormalized.Group = (1:Nhours) .÷ (hours_per_subperiod + 1e-9) .+ 1
    AnnualTSeriesNormalized.Group = convert.(Int, AnnualTSeriesNormalized.Group)

    # Stack each subproblem’s block into one column
    col_blocks = [stack(AnnualTSeriesNormalized[AnnualTSeriesNormalized.Group .== g, :], ColNames)[!, :value] for g in 1:n_subperiods]
    
    # Build final reshaped DF
    ClusteringInputDF = DataFrame(
        Dict(Symbol(feasible_ws[g]) => col_blocks[g] for g in 1:n_subperiods)
    )

    if v
        CSV.write(joinpath(output_path, "ClusteringInputDF.csv"), ClusteringInputDF)
        println("Final reshaped feature matrix size = $(size(ClusteringInputDF))")
        println("=== Completed ===") 
        println()
    end

    return ClusteringInputDF
end