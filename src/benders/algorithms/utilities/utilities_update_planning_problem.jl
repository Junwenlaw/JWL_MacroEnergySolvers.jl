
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

function update_planning_problem_multi_cuts!(m::Model,subop_sol::Dict,planning_sol::NamedTuple,linking_variables_sub::Dict)
	W = keys(subop_sol);
    @constraint(m,[w in W],subop_sol[w].theta_coeff*m[:vTHETA][w] >= subop_sol[w].op_cost + sum(subop_sol[w].lambda[i]*(variable_by_name(m,linking_variables_sub[w][i]) - planning_sol.values[linking_variables_sub[w][i]]) for i in 1:length(linking_variables_sub[w])));
end

function update_planning_problem_multi_cuts_trimming!(
    m::Model,
    subop_sol::Dict,
    planning_sol::NamedTuple,
    linking_variables_sub::Dict;
    k::Int = -1,
    protected::Bool = false
)
    W = [w for w in keys(subop_sol) if subop_sol[w].theta_coeff != 0]

    # Persistent storage (created once)
    cut_refs = get!(m.ext, :BendersCutRefs, Dict{Int,Vector{ConstraintRef}}())
    cut_meta = get!(m.ext, :BendersCutMeta, Dict{ConstraintRef,Dict{Symbol,Any}}())

    # === KEEP YOUR ORIGINAL CUT LINE ===
    cons = @constraint(m, [w in W],
        subop_sol[w].theta_coeff * m[:vTHETA][w] >=
        subop_sol[w].op_cost +
        sum(subop_sol[w].lambda[i] *
            (variable_by_name(m, linking_variables_sub[w][i]) -
             planning_sol.values[linking_variables_sub[w][i]])
            for i in 1:length(linking_variables_sub[w]))
    )
    # ==================================

    # Store references + metadata
    for w in W
        con = cons[w]

        push!(get!(cut_refs, w, ConstraintRef[]), con)

        cut_meta[con] = Dict{Symbol,Any}(
            :w => w,
            :iter_added => k,
            :protected => protected,
            :theta_coeff => subop_sol[w].theta_coeff,
            :op_cost     => subop_sol[w].op_cost,
            :lambda      => copy(subop_sol[w].lambda),
            :y_at_add    => copy(planning_sol.values),
            :last_slack  => NaN,
            :last_active_iter => -1,
        )

    end

    return nothing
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
    linking_vars_ref::Dict{Int, Vector{Tuple{VariableRef,String}}},
    adaptive_group_cut_refs::Dict{Tuple{Int,Int,Int}, ConstraintRef},
    rhs_terms_old::Dict{Tuple{Int,Int,Int}, Vector{VariableRef}};
    v::Bool=false,
    rebuild_all::Bool=true,
)

    if v
        println("\n[AdaptiveCuts] Rebuilding grouped cuts")
        println("  Iterations:  $(sort(collect(keys(historical_subop))))")
        println("  Periods:     $(sort(collect(keys(adaptive_group_map))))")
    end

	all_iters = sort(collect(keys(historical_subop)))
    sorted_iters = rebuild_all ? all_iters : [maximum(all_iters)]

    sorted_periods = sort(collect(keys(adaptive_group_map)))

	# Rebuild optimality group cuts from history
	for t in sorted_iters
		if v
			println("\n[AdaptiveCuts] Iteration $t")
			println("  Subproblems stored: $(length(historical_subop[t]))")
		end

		hist_t = historical_subop[t]

		for s in sorted_periods
			groups_s = sort(collect(keys(adaptive_group_map[s])))

			for g in groups_s
				if v
					println("    Period $s, Group $g → members: $(adaptive_group_map[s][g])")
				end

				members = adaptive_group_map[s][g]

                rhs_constant = 0.0
                coef_dict = Dict{VariableRef,Float64}()  # var_ref => Σ_w λ_w

                # Build RHS: sum_w [ f_w + λ_wᵀ(x - x*_w) ]
                for w in members

                    h = get(hist_t, w, nothing)
					
					if h === nothing || h.theta_coeff != 1
						continue
					end

                    rhs_constant += h.op_cost

                    vars_ref = linking_vars_ref[w]
                    lambdas  = h.lambda

                    @inbounds for i in 1:length(vars_ref)
                        var_ref, name = vars_ref[i]
                        λ = lambdas[i]

                        # accumulate λ across all w for this variable
                        coef_dict[var_ref] = get(coef_dict, var_ref, 0.0) + λ
                        rhs_constant -= λ * h.x_vals[name]
                    end
                end

                if v
                    println("      Built RHS: constant=$(round(rhs_constant, digits=4)), vars=$(length(coef_dict))")
                end

				key = (t, s, g)

				# create placeholder constraint first time only
				if !haskey(adaptive_group_cut_refs, key)
					if v
						println("      → Creating new cut for (t=$t, s=$s, g=$g)")
					end

					adaptive_group_cut_refs[key] =
						@constraint(m, m[:vTHETA][s,g] >= 0)
					rhs_terms_old[key] = VariableRef[]
				end

				cref = adaptive_group_cut_refs[key]

				# clear coefficients for old vars
				for var in get(rhs_terms_old, key, VariableRef[])
					set_normalized_coefficient(cref, var, 0.0)
				end
	
				# apply new coefficients (normalized form: θ - Σ λ x ≥ RHS)
				for (var, λsum) in coef_dict
					set_normalized_coefficient(cref, var, -λsum)
				end
	
				# update RHS (Σ f_w - Σ λ x*_w)
				JuMP.set_normalized_rhs(cref, rhs_constant)
	
				# store current vars for clearing next time
				rhs_terms_old[key] = collect(keys(coef_dict))
			end
		end
	end



    # Add feasibility cuts from the latest iteration
    latest_iter = maximum(keys(historical_subop))
    latest_subop = historical_subop[latest_iter]
    infeasible_ws = [w for w in keys(latest_subop) if latest_subop[w].theta_coeff == 0]

    if v
        println("\n[AdaptiveCuts] Feasibility cuts from latest iteration $latest_iter")
        println("  Infeasible subproblems: $(infeasible_ws)")
    end

    for w in infeasible_ws
        vars_ref = linking_vars_ref[w]  # Vector of (VariableRef, name)

        @constraint(
            m,
            0 >= latest_subop[w].op_cost +
                 sum(
                    latest_subop[w].lambda[i] *
                    (
                        vars_ref[i][1] -                          # VariableRef
                        latest_subop[w].x_vals[vars_ref[i][2]]    # x*_w[name]
                    )
                    for i in 1:length(vars_ref)
                 )
        )
    end
end

function update_planning_problem_fixed_group_cuts_disaggregated!(
	m::Model,
	subop_sol::Dict,
	planning_sol::NamedTuple,
	linking_variables_sub::Dict,
	fixed_group_map::Dict{Int, Dict{Int, Vector{Int}}}
)
	# Grouped optimality cuts with per-subproblem θ_w:
	#   Σ_{w∈g} θ_w ≥ Σ_{w∈g} [ f_w + λ_wᵀ(x - x̄_w) ]
	# Old cuts remain valid because they reference θ_w directly (not θ_{s,g}).
	for s in keys(fixed_group_map)
		for g in keys(fixed_group_map[s])
			members = fixed_group_map[s][g]
			feasible = [w for w in members if haskey(subop_sol, w) && subop_sol[w].theta_coeff == 1]
			isempty(feasible) && continue

			@constraint(m,
				sum(m[:vTHETA][w] for w in feasible) >=
				sum(
					subop_sol[w].op_cost +
					sum(subop_sol[w].lambda[i] *
						(variable_by_name(m, linking_variables_sub[w][i]) -
						 planning_sol.values[linking_variables_sub[w][i]])
						for i in 1:length(linking_variables_sub[w]))
					for w in feasible
				)
			)
		end
	end

	# Individual feasibility cuts
	for w in keys(subop_sol)
		if subop_sol[w].theta_coeff == 0
			@constraint(m,
				0 >= subop_sol[w].op_cost +
					 sum(subop_sol[w].lambda[i] *
						 (variable_by_name(m, linking_variables_sub[w][i]) -
						  planning_sol.values[linking_variables_sub[w][i]])
						 for i in 1:length(linking_variables_sub[w]))
			)
		end
	end
end

function update_planning_problem_adaptive_group_cuts_disaggregated!(
	m::Model,
	subop_sol::Dict,
	planning_sol::NamedTuple,
	linking_variables_sub::Dict,
	group_map::Dict{Int, Dict{Int, Vector{Int}}}
)
	# Grouped optimality cuts with per-subproblem θ_w:
	#   Σ_{w∈g} θ_w ≥ Σ_{w∈g} [ f_w + λ_wᵀ(x - x̄_w) ]
	# No rebuild needed — old cuts reference θ_w directly and remain valid across regroupings.
	for s in keys(group_map)
		for g in keys(group_map[s])
			members = group_map[s][g]
			feasible = [w for w in members if haskey(subop_sol, w) && subop_sol[w].theta_coeff == 1]
			isempty(feasible) && continue

			@constraint(m,
				sum(m[:vTHETA][w] for w in feasible) >=
				sum(
					subop_sol[w].op_cost +
					sum(subop_sol[w].lambda[i] *
						(variable_by_name(m, linking_variables_sub[w][i]) -
						 planning_sol.values[linking_variables_sub[w][i]])
						for i in 1:length(linking_variables_sub[w]))
					for w in feasible
				)
			)
		end
	end

	# Individual feasibility cuts
	for w in keys(subop_sol)
		if subop_sol[w].theta_coeff == 0
			@constraint(m,
				0 >= subop_sol[w].op_cost +
					 sum(subop_sol[w].lambda[i] *
						 (variable_by_name(m, linking_variables_sub[w][i]) -
						  planning_sol.values[linking_variables_sub[w][i]])
						 for i in 1:length(linking_variables_sub[w]))
			)
		end
	end
end
