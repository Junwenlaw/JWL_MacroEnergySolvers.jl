"""
	benders(planning_problem::Model, 
		subproblems::Union{Vector{Dict{Any, Any}}, DistributedArrays.DArray}, 
		linking_variables_sub::Dict, 
		setup::Dict,
		period_to_subproblem_map::Dict{Int,Vector{Int}}
	)

Implements a regularized Benders decomposition algorithm for solving large-scale energy systems planning problems.

## Algorithm from:
F. Pecci and J. D. Jenkins (2025). “Regularized Benders Decomposition for High Performance Capacity Expansion Models”. doi: [10.1109/TPWRS.2025.3526413](https://ieeexplore.ieee.org/document/10829583)

It's a regularized version of the Benders decomposition algorithm in:

A. Jacobson, F. Pecci, N. Sepulveda, Q. Xu, and J. Jenkins (2024). “A computationally efficient Benders decomposition for energy systems planning problems with detailed operations and time-coupling constraints.” doi: [https://doi.org/10.1287/ijoo.2023.0005](https://doi.org/10.1287/ijoo.2023.0005)

# Arguments
- `planning_problem::Model`: The upper-level problem JuMP model representing the planning decisions (e.g., investment decisions, policy budgeting variables, multi-day storage states).
- `subproblems::Union{Vector{Dict{Any, Any}},DistributedArrays.DArray}`: Collection of lower-level subproblems (i.e., the operational problems for each sub-period)
- `linking_variables_sub::Dict`: Mapping between subproblems and their associated linking variables
- `setup::Dict`: Algorithm parameters including:
	- `MaxIter`: Maximum number of iterations
	- `ConvTol`: Convergence tolerance
	- `MaxCpuTime`: Maximum CPU time allowed
	- `StabParam`: Stabilization parameter γ
	- `StabDynamic`: Boolean for dynamic stabilization adjustment
	- `IntegerInvestment`: Boolean for integer investment variables
- `reformat_logging::Bool = false`: MacroEnergySolvers will reformat logging output if set to true

# Returns
@NamedTuple containing:
- `planning_problem`: Updated upper-level problem model
- `planning_sol`: Best planning solution found
- `subop_sol`: Subproblem solutions corresponding to the best planning solution
- `LB_hist`: History of lower bounds
- `UB_hist`: History of upper bounds
- `cpu_time`: CPU time history
- `planning_sol_hist`: Solution history for linking variables
"""
function benders(planning_problem::Model,subproblems::Union{Vector{Dict{Any, Any}},DistributedArrays.DArray},linking_variables_sub::Dict,setup::Dict,period_to_subproblem_map::Dict{Int,Vector{Int}},reformat_logging::Bool=false; get_flow_func = nothing, reshape_wide_func = nothing, fixed_group_map::Union{Dict{Int,Dict{Int,Vector{Int}}},Nothing} = nothing, case_path::Union{Nothing,String}=nothing, v::Bool=false)
	
    #### Algorithm from:
    ### F. Pecci and J. D. Jenkins (2025). “Regularized Benders Decomposition for High Performance Capacity Expansion Models”. doi: https://doi.org/10.1109/TPWRS.2025.3526413

	### It's a regularized version of the Benders decomposition algorithm in:
	### A. Jacobson, F. Pecci, N. Sepulveda, Q. Xu, and J. Jenkins (2024). “A computationally efficient Benders decomposition for energy systems planning problems with detailed operations and time-coupling constraints.” doi: https://doi.org/10.1287/ijoo.2023.0005

	# Initialize the MacroEnergySolvers logger
	if reformat_logging
		old_logger = set_logger(Logging.Info)
		LOGS_REFORMATTED = true
	else
		LOGS_REFORMATTED = false
	end
	@info("Running Benders decomposition algorithm from `MacroEnergySolvers.jl`")
	
	expect_feasible_subproblems = setup[:ExpectFeasibleSubproblems];

	if expect_feasible_subproblems == true
		@info("Feasibility cuts will not be computed because ExpectFeasibleSubproblems is set to true.")
	else
		add_slacks_to_subproblems!(subproblems);
	end

	## Start solver time
	solver_start_time = time()
    
    #### Algorithm parameters:
	MaxIter = setup[:MaxIter];
    ConvTol = setup[:ConvTol];
	MaxCpuTime = setup[:MaxCpuTime];
	γ = setup[:StabParam];
	
	stab_dynamic = setup[:StabDynamic];

	if γ ≈ 0.0
		stab_method = "off";
	else
		stab_method = "int_level_set";
	end

    integer_investment = setup[:IntegerInvestment];

	integer_routine_flag = false
	planning_variables_ref = all_variables(planning_problem);
	planning_variables = name.(planning_variables_ref);

	if integer_investment == 1 && stab_method != "off"
		integer_variables = planning_variables_ref[is_integer.(planning_variables_ref)];
		binary_variables = planning_variables_ref[is_binary.(planning_variables_ref)];
		unset_integer.(integer_variables)
		unset_binary.(binary_variables)
		integer_routine_flag = true;
	end

    #### Initialize UB and LB
	planning_sol, LB = solve_planning_problem(planning_problem,planning_variables);

    UB = Inf;

    LB_hist = Float64[];
    UB_hist = Float64[];
    cpu_time = Float64[];

	planning_sol_best = deepcopy(planning_sol);
	subop_sol_best = Dict{Any,Any}()

	planning_sol_hist = [planning_sol.values[s] for s in planning_variables];

	final_group_map = nothing

	if setup[:BendersCut] == "group" && setup[:GroupType] == "adaptive"
		# Read adaptive grouping settings
		adaptive_grouping_settings_file = joinpath(case_path, "settings", "benders_adaptive_group_settings.json")
		adaptive_grouping_setup = to_string_keys(JSON3.read(read(adaptive_grouping_settings_file, String)))

		#To use subproblem dispatch results for clustering or not
		group_cfg = adaptive_grouping_setup["GroupCutFeatures"]
		include_dispatch = get(group_cfg, "IncludeDispatch", 0) == 1
		dispatch_features = adaptive_grouping_setup["DispatchFeatures"]

		# Store data for adaptive group cuts
		# keyed by iteration k, then subproblem w
		historical_subop = Dict{Int, Dict{Int, NamedTuple}}()
		adaptive_group_cut_refs = ConstraintRef[]
		adaptive_group_map = nothing
	end

    #### Run Benders iterations
    for k = 0:MaxIter
		
		start_subop_sol = time();

		planning_sol_hist = hcat(planning_sol_hist, [planning_sol.values[s] for s in planning_variables])
		
		if setup[:BendersCut] == "group" && setup[:GroupType] == "adaptive" && include_dispatch == 1
			#Run subproblems with dispatch results stored in solution for adaptive group clustering
        	subop_sol = solve_subproblems(subproblems,planning_sol,expect_feasible_subproblems;
			include_dispatch = include_dispatch, 
			dispatch_features = dispatch_features,
    		get_flow_func = get_flow_func);

		else
			subop_sol = solve_subproblems(subproblems,planning_sol,expect_feasible_subproblems);
		end

		cpu_subop_sol = time()-start_subop_sol;
		@info("Solving the subproblems required $(tidy_timing(cpu_subop_sol)) seconds")

		if setup[:BendersCut] == "group" && setup[:GroupType] == "adaptive"

			# Create dictionary to store historical results of lambda, obj-val, and x-vals
			historical_subop[k] = Dict{Int, NamedTuple}()

			#Storing historical values for cuts-reconstruction
			for w in keys(subop_sol)
				historical_subop[k][w] = (
					theta_coeff = subop_sol[w].theta_coeff,
					op_cost = subop_sol[w].op_cost,
					lambda = copy(subop_sol[w].lambda),
					x_vals = copy(planning_sol.values)
				)
			end

			@info "Stored historical subproblem cuts for iteration $k"

			iter_path = nothing
			
			if v
				println("  Number of subproblems stored: $(length(historical_subop[k]))")
				infeas = count(historical_subop[k][w].theta_coeff == 0 for w in keys(historical_subop[k]))
				println("  Infeasible subproblems this iteration: $infeas")

				# Create folder for subproblem results debugging
				output_path = joinpath(case_path, "system", adaptive_grouping_setup["OutputFolder"])
				iter_path = joinpath(output_path, "Iteration_$k")
				isdir(iter_path) || mkpath(iter_path)
			end

			BendersNumGroups = setup[:BendersNumGroups]

			@info "Clustering subproblems results for adaptive group Benders cuts"

			adaptive_group_map = run_clustering_benders_subproblems(BendersNumGroups, subop_sol, subproblems, period_to_subproblem_map, adaptive_grouping_setup, reshape_wide_func, iter_path; v=v)
		end

		if setup[:BendersCut] == "multi"
			UBnew = compute_upper_bound_multi_cuts(planning_problem,planning_sol,subop_sol);
		elseif setup[:BendersCut] == "single"
			UBnew = compute_upper_bound_single_cut(planning_problem,planning_sol,subop_sol,period_to_subproblem_map);
		elseif setup[:BendersCut] == "group" && setup[:GroupType] == "fixed"
			UBnew = compute_upper_bound_group_cuts(planning_problem, planning_sol, subop_sol, fixed_group_map)
		elseif setup[:BendersCut] == "group" && setup[:GroupType] == "adaptive"
			UBnew = compute_upper_bound_group_cuts(planning_problem, planning_sol, subop_sol, adaptive_group_map)
		else
			error("Unknown BendersCut mode $(setup[:BendersCut])")
		end

		@info "Computed UB: $UBnew"

		if UBnew < UB
			planning_sol_best = deepcopy(planning_sol);
			subop_sol_best = deepcopy(subop_sol);
			UB = UBnew;
		end

		@info("Updating the planning problem....")
		time_start_update = time()

		if setup[:BendersCut] == "multi"
			update_planning_problem_multi_cuts!(planning_problem,subop_sol,planning_sol,linking_variables_sub)
		elseif setup[:BendersCut] == "single"
			update_planning_problem_single_cut!(planning_problem,subop_sol,planning_sol,linking_variables_sub,period_to_subproblem_map)
		elseif setup[:BendersCut] == "group" && setup[:GroupType] == "fixed"
			update_planning_problem_fixed_group_cuts!(planning_problem,subop_sol,planning_sol,linking_variables_sub,fixed_group_map; v=v)
		elseif setup[:BendersCut] == "group" && setup[:GroupType] == "adaptive"
			update_planning_problem_adaptive_group_cuts!(planning_problem, historical_subop, adaptive_group_map, linking_variables_sub, adaptive_group_cut_refs; v=v)
		else
			error("Unknown BendersCut mode $(setup[:BendersCut])")
		end

		time_planning_update = time()-time_start_update
		@info("Done updating the planning problem. It took $(tidy_timing(time_planning_update)) seconds).")

		start_planning_sol = time()

		unst_planning_sol, LBnew = solve_planning_problem(planning_problem,planning_variables);

		cpu_planning_sol = time()-start_planning_sol;
		@info("Solving the planning problem required $(tidy_timing(cpu_planning_sol)) seconds")

		LB = max(LB,LBnew);
		@info("The optimal value of the planning problem is $LBnew")
		
		append!(LB_hist,LB)
        append!(UB_hist,UB)
        append!(cpu_time,time()-solver_start_time)

		running_gap = (UB-LB)/abs(LB)

		info_string = "k = $k      LB = $(round_from_tol(LB, ConvTol, 2))     UB = $(round_from_tol(UB, ConvTol, 2))       Gap = $(round_from_tol(running_gap, ConvTol, 2))       CPU Time = $(tidy_timing(cpu_time[end]))"
		if any(subop_sol[w].theta_coeff==0 for w in keys(subop_sol))
			@info("*** $info_string")
		else
			@info("$info_string")
		end

        if running_gap <= ConvTol
			if integer_routine_flag
				@info("*** Switching on integer constraints *** ")
				UB = Inf;
				set_integer.(integer_variables)
				set_binary.(binary_variables)
				planning_sol, LB = solve_planning_problem(planning_problem,planning_variables);
				planning_sol_best = deepcopy(planning_sol);
				integer_routine_flag = false;
			else
				break
			end
		elseif (cpu_time[end] >= MaxCpuTime)|| (k == MaxIter)
			break
		elseif UB==Inf
			planning_sol = deepcopy(unst_planning_sol);
		else
			if stab_method == "int_level_set"
				if stab_dynamic == true && k >= 1
					γ = update_stab_param(γ,UB_hist[end],LB_hist[end],UB_hist[end-1],LB_hist[end-1]);
				end

				start_stab_method = time()
				if  integer_investment==1 && integer_routine_flag==false
					unset_integer.(integer_variables)
					unset_binary.(binary_variables)
					for v in integer_variables
						fix(v,unst_planning_sol.values[name(v)];force=true)
					end
					for v in binary_variables
						fix(v,unst_planning_sol.values[name(v)];force=true)
					end
                    @info("Solving the interior level set problem with γ = $γ")
					planning_sol = solve_int_level_set_problem(planning_problem,planning_variables,unst_planning_sol,LB,UB,γ);
					unfix.(integer_variables)
					unfix.(binary_variables)
					set_integer.(integer_variables)
					set_binary.(binary_variables)
					set_lower_bound.(integer_variables,0.0)
					set_lower_bound.(binary_variables,0.0)
				else
                    @info("Solving the interior level set problem with γ = $γ")
					planning_sol = solve_int_level_set_problem(planning_problem,planning_variables,unst_planning_sol,LB,UB,γ);
				end
				cpu_stab_method = time()-start_stab_method;
				@info("Solving the interior level set problem required $(tidy_timing(cpu_stab_method)) seconds")
			else
				planning_sol = deepcopy(unst_planning_sol);
			end

		end

    end

	if reformat_logging && LOGS_REFORMATTED
		# Restore the old logger
		set_logger(old_logger)
	end

	if setup[:BendersCut] == "group" && setup[:GroupType] == "fixed"
		final_group_map = fixed_group_map
	elseif setup[:BendersCut] == "group" && setup[:GroupType] == "adaptive"
		final_group_map = adaptive_group_map
	end

	return (planning_problem=planning_problem,planning_sol = planning_sol_best, subop_sol = subop_sol_best,LB_hist = LB_hist,UB_hist = UB_hist,cpu_time = cpu_time, planning_sol_hist = planning_sol_hist, final_group_map = final_group_map)
end

function update_planning_problem_multi_cuts!(m::Model,subop_sol::Dict,planning_sol::NamedTuple,linking_variables_sub::Dict)
    
	W = keys(subop_sol);

    @constraint(m,[w in W],subop_sol[w].theta_coeff*m[:vTHETA][w] >= subop_sol[w].op_cost + sum(subop_sol[w].lambda[i]*(variable_by_name(m,linking_variables_sub[w][i]) - planning_sol.values[linking_variables_sub[w][i]]) for i in 1:length(linking_variables_sub[w])));

end

function update_planning_problem_single_cut!(m::Model,subop_sol::Dict,planning_sol::NamedTuple,linking_variables_sub::Dict,period_to_subproblem_map::Dict)

    periods = keys(period_to_subproblem_map)

	@constraint(m, [s in periods],
		m[:vTHETA][s] >= sum(
			subop_sol[w].op_cost +
			sum(subop_sol[w].lambda[i] *
				(variable_by_name(m, linking_variables_sub[w][i]) -
				planning_sol.values[linking_variables_sub[w][i]])
				for i in 1:length(linking_variables_sub[w])
			)
			for w in period_to_subproblem_map[s]
			if subop_sol[w].theta_coeff == 1
		)
	)

    for w in keys(subop_sol)
        if subop_sol[w].theta_coeff == 0
            @constraint(m,
                0 >= subop_sol[w].op_cost +
                     sum(
                        subop_sol[w].lambda[i] * (
                            variable_by_name(m, linking_variables_sub[w][i]) -
                            planning_sol.values[linking_variables_sub[w][i]]
                        )
                        for i in 1:length(linking_variables_sub[w])
                     )
            )
        end
    end
end


function update_planning_problem_fixed_group_cuts!(m::Model, subop_sol::Dict, planning_sol::NamedTuple, linking_variables_sub::Dict, fixed_group_map::Union{Dict{Int, Dict{Int, Vector{Int}}}, Nothing}; v::Bool=false)
	
	if v
		println("\n================ FIXED GROUP CUT DEBUG =================")

		# 1. What subproblems do we actually have?
		subop_keys = sort(collect(keys(subop_sol)))
		println("Subproblems solved (keys(subop_sol)):")
		println("  count = $(length(subop_keys))")
		println("  w     = $subop_keys")
		
		# Track all w that appear in grouping
		all_grouped_w = Int[]
		
		# 2. Loop by period and group
		for s in sort(collect(keys(fixed_group_map)))
			println("\n--- Period s = $s ---")
		
			for g in sort(collect(keys(fixed_group_map[s])))
				ws = fixed_group_map[s][g]
				append!(all_grouped_w, ws)
		
				println("  Group g = $g")
				println("    members w = $ws")
		
				# 3. Check which w are missing from subop_sol
				missing = [w for w in ws if !haskey(subop_sol, w)]
				if !isempty(missing)
					println("    ERROR: MISSING in subop_sol: $missing")
				end
		
				# 4. Check feasibility flags
				infeasible = [w for w in ws if haskey(subop_sol, w) && subop_sol[w].theta_coeff == 0]
				if !isempty(infeasible)
					println("    ⚠ infeasible w (theta_coeff = 0): $infeasible")
				end
			end
		end
		
		# 5. Cross-period sanity checks
		println("\n--- Cross-period checks ---")
		
		unique_grouped_w = sort(unique(all_grouped_w))
		println("Total grouped w count      = $(length(all_grouped_w))")
		println("Unique grouped w           = $(length(unique_grouped_w))")
		println("Unique grouped w values    = $unique_grouped_w")
		
		# w in subop_sol but never grouped
		ungrouped = setdiff(subop_keys, unique_grouped_w)
		if !isempty(ungrouped)
			println("⚠ w present in subop_sol but NOT in any group:")
			println("  $ungrouped")
		end
		
		# w grouped but not solved
		grouped_not_solved = setdiff(unique_grouped_w, subop_keys)
		if !isempty(grouped_not_solved)
			println("ERROR: w grouped but NOT in subop_sol:")
			println("  $grouped_not_solved")
		end
		
		println("========================================================\n")
	end
	
	#Grouped optimality cuts
	@constraint(m,
		[s in sort(collect(keys(fixed_group_map))),
			g in sort(collect(keys(fixed_group_map[s])) )],
		m[:vTHETA][s, g] >= sum(
			subop_sol[w].op_cost +
			sum(
				subop_sol[w].lambda[i] *
				( variable_by_name(m, linking_variables_sub[w][i]) -
					planning_sol.values[linking_variables_sub[w][i]] )
				for i in 1:length(linking_variables_sub[w])
			)
			for w in fixed_group_map[s][g]
			if subop_sol[w].theta_coeff == 1
		)
	)

	#Individual feasibility cuts
    for w in keys(subop_sol)
        if subop_sol[w].theta_coeff == 0
            @constraint(m,
                0 >= subop_sol[w].op_cost +
                     sum(
                        subop_sol[w].lambda[i] * (
                            variable_by_name(m, linking_variables_sub[w][i]) -
                            planning_sol.values[linking_variables_sub[w][i]]
                        )
                        for i in 1:length(linking_variables_sub[w])
                     )
            )
        end
    end
end


function update_planning_problem_adaptive_group_cuts!(
    m::Model,
    historical_subop::Dict{Int, Dict{Int, NamedTuple}},
    adaptive_group_map::Dict{Int, Dict{Int, Vector{Int}}},
    linking_variables_sub::Dict,
    adaptive_group_cut_refs::Vector{ConstraintRef};
	v::Bool=false
)

	if v
		latest_iter = maximum(keys(historical_subop))
    	latest_subop = historical_subop[latest_iter]
		println("\n================ ADAPTIVE GROUP CUT DEBUG =================")

		# 1. What subproblems do we actually have?
		subop_keys = sort(collect(keys(latest_subop)))
		println("Subproblems solved (keys(latest_subop)):")
		println("  count = $(length(subop_keys))")
		println("  w     = $subop_keys")
		
		# Track all w that appear in grouping
		all_grouped_w = Int[]
		
		# 2. Loop by period and group
		for s in sort(collect(keys(adaptive_group_map)))
			println("\n--- Period s = $s ---")
		
			for g in sort(collect(keys(adaptive_group_map[s])))
				ws = adaptive_group_map[s][g]
				append!(all_grouped_w, ws)
		
				println("  Group g = $g")
				println("    members w = $ws")
		
				# 3. Check which w are missing from latest_subop
				missing = [w for w in ws if !haskey(latest_subop, w)]
				if !isempty(missing)
					println("    ERROR: MISSING in latest_subop: $missing")
				end
		
				# 4. Check feasibility flags
				infeasible = [w for w in ws if haskey(latest_subop, w) && latest_subop[w].theta_coeff == 0]
				if !isempty(infeasible)
					println("    ⚠ infeasible w (theta_coeff = 0): $infeasible")
				end
			end
		end
		
		# 5. Cross-period sanity checks
		println("\n--- Cross-period checks ---")
		
		unique_grouped_w = sort(unique(all_grouped_w))
		println("Total grouped w count      = $(length(all_grouped_w))")
		println("Unique grouped w           = $(length(unique_grouped_w))")
		println("Unique grouped w values    = $unique_grouped_w")
		
		# w in latest_subop but never grouped
		ungrouped = setdiff(subop_keys, unique_grouped_w)
		if !isempty(ungrouped)
			println("⚠ w present in latest_subop but NOT in any group:")
			println("  $ungrouped")
		end
		
		# w grouped but not solved
		grouped_not_solved = setdiff(unique_grouped_w, subop_keys)
		if !isempty(grouped_not_solved)
			println("ERROR: w grouped but NOT in latest_subop:")
			println("  $grouped_not_solved")
		end
		
		println("========================================================\n")
	end

    # --------------------------------------------------
    # 0. Sanity checks
    # --------------------------------------------------
    @assert !isempty(historical_subop) "historical_subop is empty!"
    @assert !isempty(adaptive_group_map) "adaptive_group_map is empty!"

	if v
		println("\n================ Adaptive Group Cut Update ================")
		println("Historical iterations available: $(sort(collect(keys(historical_subop))))")
		println("Deleting $(length(adaptive_group_cut_refs)) existing adaptive group cuts")
	end

    # --------------------------------------------------
    # 1. Delete existing group cuts
    # --------------------------------------------------
    
    for cref in adaptive_group_cut_refs
        delete(m, cref)
    end
    empty!(adaptive_group_cut_refs)

    num_cuts_added  = 0
    num_terms_added = 0

    # --------------------------------------------------
    # 2. Rebuild optimality group cuts from history
    # --------------------------------------------------
	if v
    	println("\nRebuilding group optimality cuts from historical iterations")
	end

    for t in sort(collect(keys(historical_subop)))
		hist_t = historical_subop[t]
		feasible_ws   = [w for w in keys(hist_t) if hist_t[w].theta_coeff == 1]
		infeasible_ws = [w for w in keys(hist_t) if hist_t[w].theta_coeff == 0]
	
		if v
			println("\n-- Iteration $t --")
			println("  Subproblems stored: $(length(hist_t))")
			println("  Feasible subproblems   (θ=1): $(length(feasible_ws))")
			println("  Infeasible subproblems (θ=0): $(length(infeasible_ws))")
		end
	
		for s in sort(collect(keys(adaptive_group_map)))
			if v
				println("    Period $s:")
			end
	
			for g in sort(collect(keys(adaptive_group_map[s])))
	
				members = adaptive_group_map[s][g]
				if v
					println("      Group $g → members = $members")
				end
	
				rhs = sum(
					hist_t[w].op_cost +
					sum(
						hist_t[w].lambda[i] *
						(
							variable_by_name(m, linking_variables_sub[w][i]) -
							hist_t[w].x_vals[linking_variables_sub[w][i]]
						)
						for i in 1:length(linking_variables_sub[w])
					)
					for w in members
					if hist_t[w].theta_coeff == 1
				)
	
				cref = @constraint(m, m[:vTHETA][s, g] >= rhs)
				push!(adaptive_group_cut_refs, cref)
	
				num_cuts_added += 1
			end
		end
	end
	
	if v
		println("\nGroup cut rebuild summary:")
		println("  Total group cuts added  = $num_cuts_added")
		println("  Total subproblem terms  = $num_terms_added")
	end

    # --------------------------------------------------
    # 3. Add feasibility cuts from the latest iteration
    # --------------------------------------------------
    latest_iter = maximum(keys(historical_subop))
    latest_subop = historical_subop[latest_iter]
	infeasible_ws = [w for w in keys(latest_subop) if latest_subop[w].theta_coeff == 0]

	if v
		println("\nLatest iteration selected for feasibility cuts: $latest_iter")
		println("Subproblems in latest iteration: $(length(latest_subop))")
		println("Infeasible subproblems in latest iteration: $(infeasible_ws)")
	end

    for w in infeasible_ws

		if v
        	println("  Adding feasibility cut for subproblem w = $w")
		end

        @constraint(
            m,
            0 >= latest_subop[w].op_cost +
                 sum(
                    latest_subop[w].lambda[i] *
                    (
                        variable_by_name(m, linking_variables_sub[w][i]) -
                        latest_subop[w].x_vals[linking_variables_sub[w][i]]
                    )
                    for i in 1:length(linking_variables_sub[w])
                 )
        )
    end
end



function update_stab_param(γ,UB,LB,UB_old,LB_old)
	
	r=(UB_old-UB)/(UB_old-(LB+γ*(UB_old-LB)))
					
	ap=(UB_old-UB)
	pp=(UB_old-(LB+γ*(UB_old-LB)))
	@info(r, ap, pp)
	if ap>=0 && pp>=0
		if r<=0.2
			γ=0.9-0.5*(0.9-γ)
			@info("Increase γ: ", γ)
		elseif 0.2<r<0.8
			γ=γ
			@info("Keep γ: ", γ)
		else
			γ=0.5*γ
			@info("Decrease γ: ", γ)
		end
	end
	
	return γ
end

function compute_upper_bound_multi_cuts(m::Model,planning_sol::NamedTuple,subop_sol::Dict)
	
	any(subop_sol[w].theta_coeff==0 for w in keys(subop_sol)) && return Inf;

	point = Dict(m[:vTHETA][w] => subop_sol[w].op_cost for w in keys(subop_sol));

	UB = planning_sol.fixed_cost + value(x -> point[x], m[:eApproximateVariableCost])
	
	return UB
end

function compute_upper_bound_single_cut(m::Model,planning_sol::NamedTuple,subop_sol::Dict,period_to_subproblem_map::Dict)

    any(subop_sol[w].theta_coeff == 0 for w in keys(subop_sol)) && return Inf

	point = Dict(m[:vTHETA][s] => sum(subop_sol[w].op_cost for w in period_to_subproblem_map[s]) for s in keys(period_to_subproblem_map))
	
	UB = planning_sol.fixed_cost + value(x -> point[x], m[:eApproximateVariableCost])

    return UB
end

function compute_upper_bound_group_cuts(
    m::Model,
    planning_sol::NamedTuple,
    subop_sol::Dict,
    group_map::Dict{Int, Dict{Int, Vector{Int}}}
)
    any(subop_sol[w].theta_coeff == 0 for w in keys(subop_sol)) && return Inf

    point = Dict(
        m[:vTHETA][s, g] => sum(subop_sol[w].op_cost for w in group_map[s][g])
        for s in keys(group_map)
        for g in keys(group_map[s])
    )

    UB = planning_sol.fixed_cost + value(x -> point[x], m[:eApproximateVariableCost])

    return UB
end






